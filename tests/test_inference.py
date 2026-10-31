import json
import subprocess
import tempfile
import threading
import tomllib
import unittest
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.shared import server
from src.tuning import main as tuning


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.config = server.ServerConfig(
            backend="vllm",
            quant="Qwen/Qwen3.8-27B-FP8",
            context=196608,
            slots=16,
            kv="fp8",
        )

    def test_official_checkpoint_skips_gguf_downloads(self):
        with (
            patch.object(server, "snapshot_download", return_value="/models/fp8") as snapshot,
            patch.object(server, "hf_hub_download") as gguf,
        ):
            files = server.download_model("Qwen/Qwen3.8-27B", self.config)
        snapshot.assert_called_once_with("Qwen/Qwen3.8-27B-FP8")
        gguf.assert_not_called()
        self.assertEqual(files, server.ModelFiles(Path("/models/fp8")))

    def test_vllm_keeps_base_alias_and_per_request_context(self):
        command = server.server_command(
            server.ModelFiles(Path("/models/fp8")), "Qwen/Qwen3.8-27B", self.config
        )
        self.assertEqual(command[:3], ["vllm", "serve", "/models/fp8"])
        self.assertEqual(command[command.index("--served-model-name") + 1], "Qwen/Qwen3.8-27B")
        self.assertEqual(command[command.index("--max-model-len") + 1], "196608")
        self.assertNotIn("--speculative-config", command)
        self.assertNotIn("--mmproj", command)
        defaults = json.loads(command[command.index("--override-generation-config") + 1])
        self.assertEqual(
            (defaults["temperature"], defaults["top_p"], defaults["top_k"]), (1, 0.95, 20)
        )
        drafted = server.server_command(
            server.ModelFiles(Path("/models/fp8")),
            "Qwen/Qwen3.8-27B",
            self.config._replace(draft=3),
        )
        self.assertEqual(
            json.loads(drafted[drafted.index("--speculative-config") + 1]),
            {"method": "mtp", "num_speculative_tokens": 3},
        )

    def test_llama_preserves_total_context_and_external_mtp(self):
        files = server.ModelFiles(Path("model.gguf"), Path("mmproj.gguf"), Path("mtp.gguf"))
        config = server.ServerConfig("UD-Q4_K_M", 98304, 4, "q4_0", draft=2)
        command = server.server_command(files, "Qwen/Qwen3.8-27B", config)
        self.assertEqual(command[0], "llama-server")
        self.assertEqual(command[command.index("--ctx-size") + 1], "393216")
        self.assertEqual(command[command.index("--spec-draft-model") + 1], "mtp.gguf")

    def test_startup_failure_stops_worker_process_group(self):
        process = Mock(pid=1234)
        process.wait.side_effect = [subprocess.TimeoutExpired("vllm", 30), 0]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(server.subprocess, "Popen", return_value=process) as launch,
            patch.object(server.subprocess, "run") as cleanup,
            patch.object(server.socket, "gethostname", return_value="pipeline"),
            patch.object(server, "_wait_until_ready", side_effect=TimeoutError("startup")),
            patch.object(server.os, "killpg") as kill,
            self.assertRaisesRegex(TimeoutError, "startup"),
            server.serve(
                server.ModelFiles(Path("/models/fp8")),
                "Qwen/Qwen3.8-27B",
                Path(directory) / "server.log",
                self.config,
            ),
        ):
            self.fail("Server yielded before readiness")
        self.assertEqual(kill.call_count, 2)
        self.assertEqual(kill.call_args_list[0].args, (1234, server.signal.SIGTERM))
        self.assertEqual(kill.call_args_list[1].args, (1234, server.signal.SIGKILL))
        command = launch.call_args.args[0]
        self.assertEqual(command[:3], ["docker", "run", "--rm"])
        self.assertEqual(command[command.index("--network") + 1], "container:pipeline")
        self.assertEqual(command[command.index("--volumes-from") + 1], "pipeline")
        self.assertEqual(command[command.index("--pid") + 1], "container:pipeline")
        image = command.index("vllm/vllm-openai:latest")
        self.assertEqual(command[image + 1], "/models/fp8")
        self.assertNotIn("serve", command[image + 1 :])
        container = command[command.index("--name") + 1]
        self.assertEqual(cleanup.call_args.args[0], ["docker", "rm", "--force", container])


class TuningTests(unittest.TestCase):
    def test_h100_search_combines_batching_concurrency_and_mtp(self):
        options = tomllib.loads(Path("tuning.toml").read_text())
        configs = tuning.configurations(options["h100"])
        self.assertEqual(len(configs), 12)
        self.assertEqual({config.draft for config in configs}, {None, 2, 3})
        self.assertEqual({config.batched_tokens for config in configs}, {8192, 16384})
        self.assertEqual({config.slots for config in configs}, {8, 16})
        self.assertTrue(all(config.backend == "vllm" for config in configs))
        self.assertTrue(
            all(config.backend == "llama.cpp" for config in tuning.configurations(options["v100"]))
        )

    def test_standard_usage_over_wall_time_for_both_backends(self):
        for backend in ("vllm", "llama.cpp"):
            with self.subTest(backend=backend):
                requests = []

                class Handler(BaseHTTPRequestHandler):
                    def do_POST(self, requests=requests):
                        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                        requests.append(body)
                        response = json.dumps({"usage": {"completion_tokens": 8}}).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(response)))
                        self.end_headers()
                        self.wfile.write(response)

                    def log_message(self, *args):
                        pass

                with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
                    thread = threading.Thread(target=http.serve_forever)
                    thread.start()
                    try:
                        config = server.ServerConfig("quant", 8192, 2, "auto", backend=backend)
                        with (
                            patch.object(tuning, "PORT", http.server_port),
                            patch.object(tuning, "MAX_TOKENS", 8),
                            patch.object(tuning, "REPEATS", 2),
                            patch.object(tuning, "download_model"),
                            patch.object(tuning, "serve", return_value=nullcontext()),
                            patch.object(
                                tuning,
                                "time",
                                SimpleNamespace(perf_counter=Mock(side_effect=[10, 12])),
                            ),
                        ):
                            result = tuning.measure(
                                Path("unused.log"),
                                [{"role": "user", "content": "Hello"}],
                                config,
                                "Qwen/Qwen3.8-27B",
                            )
                    finally:
                        http.shutdown()
                        thread.join()
                self.assertEqual(result, 16.0)
                self.assertEqual(len(requests), 6)
                self.assertTrue(all(body["model"] == "Qwen/Qwen3.8-27B" for body in requests))
                self.assertEqual("cache_prompt" in requests[0], backend == "llama.cpp")

    def test_download_failure_does_not_require_server_log(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(tuning, "download_model", side_effect=OSError("download failed")),
        ):
            result = tuning.measure(
                Path(directory) / "missing.log",
                [],
                server.ServerConfig("quant", 8192, 1, "auto"),
                "Qwen/Qwen3.8-27B",
            )
        self.assertEqual(result, "OSError: download failed")


if __name__ == "__main__":
    unittest.main()
