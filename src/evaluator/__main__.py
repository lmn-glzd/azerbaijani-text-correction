import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import TextIO

import hydra
import requests
from omegaconf import DictConfig, OmegaConf
from openai import AsyncOpenAI

from evaluator.runner import Sampling, evaluate_dataset
from vllm_client.tokenizer import Tokenizer


class ServerError(RuntimeError):
    """The vLLM server failed to start or stopped while serving."""


def build_server_command(cfg: DictConfig) -> list[str]:
    # A LoRA adapter is served on top of model.path under model.name, so
    # requests addressed to model.name go through the adapter.
    lora = cfg.model.get("lora")
    served_name = f"{cfg.model.name}-base" if lora else cfg.model.name

    command = [
        "vllm",
        "serve",                    cfg.model.path,
        "--served-model-name",      served_name,
        "--host",                   str(cfg.connection.host),
        "--port",                   str(cfg.connection.port),
        "--tensor-parallel-size",   str(cfg.tensor_parallel_size),
        "--gpu-memory-utilization", str(cfg.gpu_memory_utilization),
        "--max-model-len",          str(cfg.model.seq_length_for_slot),
        "--max-num-seqs",           str(cfg.concurrent_calls),
        "--dtype",                  cfg.model.dtype,
    ]

    if "Gemma4" in cfg.model.name or "gemma-4" in str(cfg.model.path).lower():
        command += ["--max-num-batched-tokens", "2496"]

    if lora:
        command += ["--enable-lora", "--lora-modules", f"{cfg.model.name}={lora}"]
        if max_rank := cfg.model.get("max_lora_rank"):
            command += ["--max-lora-rank", str(max_rank)]

    if cfg.model.get("chat_template"):
        command += ["--chat-template", cfg.model.chat_template]

    return command


def start_server(command: list[str], log_file: TextIO) -> subprocess.Popen:
    try:
        # Own process group, so stop_server can also stop vLLM's EngineCore and
        # GPU workers, which are separate processes that outlive the API server.
        return subprocess.Popen(
            command, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True
        )
    except FileNotFoundError as e:
        raise ServerError(
            "`vllm` executable not found. Is vLLM installed in this environment?"
        ) from e


def _signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_server(server: subprocess.Popen, grace: float = 30.0) -> None:
    # Signal the whole process group: terminating only the `vllm serve` process
    # leaves EngineCore and the GPU workers running as orphans that hold the GPUs.
    pgid = server.pid  # start_new_session=True makes the server its group leader
    _signal_group(pgid, signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and _group_alive(pgid):
        server.poll()  # reap the leader if it already exited
        time.sleep(1)
    if _group_alive(pgid):
        # vLLM can hang on shutdown with workers still holding the GPU.
        _signal_group(pgid, signal.SIGKILL)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and _group_alive(pgid):
            server.poll()
            time.sleep(0.2)
        if _group_alive(pgid):
            print(f"[server] processes of group {pgid} still alive after SIGKILL", file=sys.stderr)
    server.wait()


async def wait_for_server(
    server: subprocess.Popen,
    url: str,
    timeout: float,
    interval: float,
    log_path: Path,
) -> None:
    print("Waiting for vLLM-server...")
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        # A crashed server never answers, so waiting out the timeout would
        # only hide the real cause.
        if (code := server.poll()) is not None:
            raise ServerError(
                f"vLLM server exited with code {code} before it became ready. "
                f"See {log_path}"
            )

        try:
            r = await asyncio.to_thread(requests.get, url, timeout=5)
            if r.status_code == 200:
                print("Server is ready")
                return
        except (requests.ConnectionError, requests.Timeout):
            pass

        await asyncio.sleep(interval)

    raise ServerError(
        f"vLLM server not ready at {url} after {timeout}s. See {log_path}"
    )


async def main(cfg: DictConfig) -> None:
    container = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    cfg = OmegaConf.create(container)

    system_prompt = cfg.dataset.get("system_prompt", cfg.system_prompt)
    user_prompt   = cfg.dataset.get("user_prompt", cfg.get("user_prompt"))

    sampling = Sampling(
        temperature    = cfg.model.temperature,
        top_k          = cfg.model.top_k,
        top_p          = cfg.model.top_p,
        repeat_penalty = cfg.model.repeat_penalty,
    )

    # Sent only when set, so templates without a thinking mode are untouched.
    enable_thinking = cfg.model.get("enable_thinking")
    chat_template_kwargs = None if enable_thinking is None else {"enable_thinking": enable_thinking}

    # The server's output goes to a file, so a failed start can be diagnosed.
    log_path = Path(cfg.experiment_dir) / "vllm.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "w", encoding="utf-8") as log_file:
        server = None
        try:
            server = start_server(build_server_command(cfg), log_file)

            await wait_for_server(
                server   = server,
                url      = cfg.connection.health,
                timeout  = cfg.connection.timeout,
                interval = cfg.connection.interval,
                log_path = log_path,
            )

            async with AsyncOpenAI(base_url=f"{cfg.connection.url}/v1", api_key="none") as client:
                await evaluate_dataset(
                    client          = client,
                    model_name      = cfg.model.name,
                    system_prompt   = system_prompt,
                    user_prompt     = user_prompt,
                    user_field      = cfg.dataset.user_field,
                    assistant_field = cfg.dataset.assistant_field,
                    tokenizer       = Tokenizer(base_url=cfg.connection.url),
                    filepath        = cfg.dataset.path,
                    sampling        = sampling,
                    limit           = None if cfg.model.limit == -1 else cfg.model.limit,
                    output_dir      = cfg.experiment_dir,
                    concurrency     = cfg.concurrent_calls,
                    chat_template_kwargs = chat_template_kwargs,
                )
        except ServerError as e:
            print(f"[server] {e}", file=sys.stderr)
            raise
        except Exception as e:
            # The server may have died mid-run; that explains most request errors.
            if server is not None and server.poll() is not None:
                print(
                    f"[evaluation] vLLM server exited with code {server.returncode} "
                    f"during evaluation. See {log_path}",
                    file=sys.stderr,
                )
            else:
                print(f"[evaluation] {type(e).__name__}: {e}", file=sys.stderr)
            raise
        finally:
            if server is not None:
                stop_server(server)


@hydra.main(config_path="configs", config_name="config", version_base=None)
def initialize_and_run(cfg: DictConfig) -> None:
    # SIGTERM/SIGHUP (kill, closed terminal) would otherwise end the evaluator
    # without running main()'s cleanup, leaving the vLLM server on the GPUs.
    def _exit_on_signal(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _exit_on_signal)
    asyncio.run(main(cfg))


if __name__ == "__main__":
    initialize_and_run()
