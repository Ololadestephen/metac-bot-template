import asyncio
import contextlib
import io
import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import litellm
import requests
import yaml
from forecasting_tools import GeneralLlm, MonetaryCostManager

import main
from bot_helpers import check_environment


class BotTests(unittest.TestCase):
    def test_only_minibench_workflow_is_scheduled(self):
        workflow_dir = Path(__file__).parent / ".github" / "workflows"
        for path in workflow_dir.glob("*.yaml"):
            with self.subTest(workflow=path.name):
                workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
                triggers = workflow["on"]
                self.assertIn("workflow_dispatch", triggers)
                if path.name == "run_bot_on_tournament.yaml":
                    self.assertEqual(set(triggers), {"workflow_dispatch", "schedule"})
                    self.assertEqual(triggers["schedule"], [{"cron": "7,27,47 * * * *"}])
                    self.assertEqual(triggers["workflow_dispatch"]["inputs"]["chained"]["type"], "boolean")
                    self.assertEqual(triggers["workflow_dispatch"]["inputs"]["chained"]["default"], "false")
                    self.assertEqual(workflow["concurrency"], {"group": "${{ github.workflow }}", "cancel-in-progress": "false"})
                    run_step = next(step for step in workflow["jobs"]["forecast_job"]["steps"] if step.get("name") == "Run bot")
                    self.assertEqual(run_step["run"].strip(), "uv run python main.py")
                    self.assertEqual(run_step["env"]["MAX_LLM_COST_USD"], "1.0")
                    job = workflow["jobs"]["forecast_job"]
                    self.assertEqual(job["permissions"], {"contents": "read", "actions": "write"})
                    wait_job = workflow["jobs"]["chain_wait"]
                    self.assertEqual(wait_job["if"], "${{ github.event_name == 'workflow_dispatch' && inputs.chained }}")
                    self.assertEqual(wait_job["environment"], "minibench-wait")
                    self.assertEqual(wait_job["timeout-minutes"], "2")
                    self.assertEqual(job["needs"], "chain_wait")
                    self.assertEqual(job["if"], "${{ !cancelled() && (needs.chain_wait.result == 'success' || needs.chain_wait.result == 'skipped') }}")
                    self.assertEqual(job["timeout-minutes"], "40")
                    self.assertEqual(run_step["timeout-minutes"], "35")
                    chain = job["steps"][-1]
                    self.assertEqual(chain["name"], "Chain next MiniBench run")
                    self.assertEqual(chain["if"], "${{ always() && !cancelled() && github.ref == format('refs/heads/{0}', github.event.repository.default_branch) && vars.SELF_CHAIN != 'false' }}")
                    self.assertEqual(chain["env"]["GH_TOKEN"], "${{ github.token }}")
                    self.assertEqual(chain["env"]["DEFAULT_BRANCH"], "${{ github.event.repository.default_branch }}")
                    self.assertNotIn("sleep", chain["run"])
                    self.assertIn('gh workflow run run_bot_on_tournament.yaml --ref "$DEFAULT_BRANCH" -f chained=true', chain["run"])
                    self.assertIn('repos/$GH_REPO/environments/minibench-wait', chain["run"])
                    self.assertIn('select(.type == "wait_timer")', chain["run"])
                else:
                    self.assertEqual(set(triggers), {"workflow_dispatch"})

    def test_chain_wait_and_dispatch_script(self):
        path = Path(__file__).parent / ".github/workflows/run_bot_on_tournament.yaml"
        workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        script = workflow["jobs"]["forecast_job"]["steps"][-1]["run"]
        stubs = '''
gh() {
  if [[ "$1" == api ]]; then
    if [[ "$TIMER" == missing ]]; then return 1; fi
    printf '%s\\n' "$TIMER"
  else
    printf 'dispatch: %s\\n' "$*"
  fi
}
'''
        for timer in ("missing", "0", "9", "invalid", "10", "18"):
            with self.subTest(timer=timer):
                result = subprocess.run(["bash", "-e", "-o", "pipefail"], input=stubs + script, text=True, capture_output=True, env={**os.environ, "TIMER": timer, "GH_REPO": "owner/repo", "DEFAULT_BRANCH": "main"}, check=True)
                if timer in ("10", "18"):
                    self.assertIn("dispatch: workflow run run_bot_on_tournament.yaml --ref main -f chained=true", result.stdout)
                    self.assertNotIn("::warning::", result.stdout)
                else:
                    self.assertNotIn("dispatch:", result.stdout)
                    self.assertIn("::warning::", result.stdout)

    @staticmethod
    def forecast_error(status=405, message="Question 47104 is already closed to forecasting !", url="https://www.metaculus.com/api/questions/forecast/"):
        response = requests.Response()
        response.status_code = status
        response.url = url
        response._content = json.dumps({"error": message}).encode()
        error = RuntimeError("Error while processing question url: https://www.metaculus.com/questions/46846")
        error.__cause__ = requests.HTTPError(message, response=response)
        return error

    def test_closed_forecast_is_skipped_without_failing_run(self):
        forecast = AsyncMock(return_value=[self.forecast_error()])
        with patch.object(main.FallTemplateBot2026, "forecast_on_tournament", forecast), patch.object(main, "check_environment"), patch("sys.argv", ["main.py"]), contextlib.redirect_stdout(io.StringIO()), self.assertLogs(main.logger, level="INFO") as logs:
            main.run_with_budget()
        self.assertTrue(any("Skipping question closed before forecast submission" in line for line in logs.output))

    def test_other_forecast_errors_still_fail_run(self):
        errors = [self.forecast_error(status=status) for status in (400, 403, 404, 429, 500)]
        errors += [self.forecast_error(message="Method not allowed"), self.forecast_error(url="https://www.metaculus.com/api/comments/"), self.forecast_error(url="https://example.com/api/questions/forecast/"), RuntimeError("already closed to forecasting")]
        for error in errors:
            with self.subTest(error=error), patch.object(main.FallTemplateBot2026, "forecast_on_tournament", AsyncMock(return_value=[self.forecast_error(), error])), patch.object(main, "check_environment"), patch("sys.argv", ["main.py"]), contextlib.redirect_stdout(io.StringIO()), self.assertLogs(level="ERROR"), self.assertRaisesRegex(RuntimeError, "1 errors occurred while forecasting"):
                main.run_with_budget()

    def test_malformed_closed_responses_are_not_skips(self):
        for body in (b"not json", b"[]", b'{"error": null}'):
            error = self.forecast_error()
            error.__cause__.response._content = body
            self.assertFalse(main._is_closed_forecast_error(error))
        error = requests.HTTPError("Question 47104 is already closed to forecasting !")
        self.assertFalse(main._is_closed_forecast_error(error))

    def test_default_budget_is_one_dollar(self):
        def check_budget():
            self.assertEqual(MonetaryCostManager.get_active_cost_managers()[-1].hard_limit, 1.0)

        with patch.dict(os.environ, {}, clear=True), patch.object(main, "main", side_effect=check_budget), contextlib.redirect_stdout(io.StringIO()):
            main.run_with_budget()

    def test_near_only_environment_and_construction(self):
        with patch.dict(os.environ, {"NEARAI_API_KEY": "dummy", "METACULUS_TOKEN": "dummy"}, clear=True):
            check_environment()
            bot = main.FallTemplateBot2026(publish_reports_to_metaculus=False)
        llms = [bot.get_llm(role, "llm") for role in ("default", "summarizer", "researcher", "parser")]
        self.assertTrue(all(llm.model == "openai/openai/gpt-6-luna" for llm in llms))
        self.assertTrue(all(llm is llms[0] for llm in llms))
        self.assertEqual(llms[0].litellm_kwargs["api_base"], "https://cloud-api.near.ai/v1")
        self.assertEqual(llms[0].litellm_kwargs["api_key"], "dummy")
        self.assertEqual(llms[0].litellm_kwargs["max_tokens"], 8192)
        self.assertEqual(bot._max_concurrent_questions, 5)
        self.assertEqual(bot._concurrency_limiter._value, 5)

    def test_reservation_uses_token_counter_and_output_bound(self):
        llm = main.BudgetedNearLlm()
        for prompt in ("", "Forecast this question"):
            with patch.object(litellm, "token_counter", return_value=100) as counter:
                self.assertAlmostEqual(llm._estimate_max_cost(prompt), 100 * 0.25e-6 + 8192 * 0.75e-6)
            counter.assert_called_once_with(model=llm.model, messages=llm.model_input_to_message(prompt))

    def test_unknown_model_pricing_rejected(self):
        for model in ("", "openai/unknown-model"):
            with patch.dict(os.environ, {"NEARAI_MODEL": model}), self.assertRaisesRegex(ValueError, "Unknown NEAR AI pricing"):
                main.BudgetedNearLlm()

    def test_registered_pricing(self):
        main.BudgetedNearLlm()
        cost = litellm.completion_cost(
            completion_response=litellm.ModelResponse(
                model="openai/openai/gpt-6-luna",
                usage={"prompt_tokens": 1_000, "completion_tokens": 1_000, "total_tokens": 2_000},
            ),
        )
        self.assertAlmostEqual(cost, 0.00060)

    def test_missing_key_rejected(self):
        with patch.dict(os.environ, {"METACULUS_TOKEN": "dummy"}, clear=True):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                check_environment()

    def test_other_provider_key_without_near_rejected(self):
        with patch.dict(os.environ, {"METACULUS_TOKEN": "dummy", "OPENROUTER_API_KEY": "dummy"}, clear=True):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                check_environment()

    def test_budget_summary_on_empty_run_and_error(self):
        for error in (None, RuntimeError("failed")):
            output = io.StringIO()
            with patch.dict(os.environ, {"MAX_LLM_COST_USD": "0.5"}), patch.object(main, "main", side_effect=error), contextlib.redirect_stdout(output):
                if error:
                    with self.assertRaises(RuntimeError):
                        main.run_with_budget()
                else:
                    main.run_with_budget()
            self.assertIn("LLM cost spent: $0.000000 (cap: $0.500000)", output.getvalue())

    def test_invalid_budget(self):
        for value in ("0", "-1", "nan", "inf", "invalid", ""):
            with patch.dict(os.environ, {"MAX_LLM_COST_USD": value}), self.assertRaises(ValueError):
                main.run_with_budget()

    def test_minibench_only_empty_dispatch(self):
        forecast = AsyncMock(return_value=[])
        with patch.object(main.FallTemplateBot2026, "forecast_on_tournament", forecast), patch.object(main, "check_environment"), patch("sys.argv", ["main.py"]), contextlib.redirect_stdout(io.StringIO()):
            main.run_with_budget()
        forecast.assert_awaited_once_with(main.MetaculusClient.CURRENT_MINIBENCH_ID, return_exceptions=True)


class CostTests(unittest.IsolatedAsyncioTestCase):
    async def test_litellm_near_cost_and_cap(self):
        llm = main.BudgetedNearLlm()
        llm.litellm_kwargs["mock_response"] = "Probability: 50%"
        llm.litellm_kwargs["api_key"] = "dummy"
        with MonetaryCostManager(llm._estimate_max_cost("Give a probability")) as cm, MonetaryCostManager(), patch(
            "forecasting_tools.ai_models.general_llm.acompletion", wraps=litellm.acompletion
        ) as completion:
            answer = await llm.invoke("Give a probability")
            self.assertEqual(answer, "Probability: 50%")
            self.assertGreater(cm.current_usage, 0)
            self.assertEqual(completion.call_args.kwargs["model"], "openai/openai/gpt-6-luna")
            self.assertEqual(completion.call_args.kwargs["api_base"], "https://cloud-api.near.ai/v1")
            self.assertEqual(completion.call_args.kwargs["api_key"], "dummy")
            self.assertNotIn("tools", completion.call_args.kwargs)
            spent = cm.current_usage
            with patch.object(GeneralLlm, "_mockable_direct_call_to_model", new_callable=AsyncMock) as call:
                with self.assertRaises(RuntimeError):
                    await llm._mockable_direct_call_to_model("Give a probability")
                call.assert_not_awaited()
            self.assertEqual(cm.current_usage, spent)
        print(f"NEAR LiteLLM mock-response tracked cost: ${spent:.9f}; next call blocked")

    async def test_exact_cap_blocks_concurrent_calls(self):
        llm = main.BudgetedNearLlm()

        async def charged_call(prompt):
            await asyncio.sleep(0)
            MonetaryCostManager.increase_current_usage_in_parent_managers(0.5)
            return "ok"

        with MonetaryCostManager(0.5), patch.object(llm, "_estimate_max_cost", return_value=0.5), patch.object(GeneralLlm, "_mockable_direct_call_to_model", side_effect=charged_call) as call:
            results = await asyncio.gather(*(llm._mockable_direct_call_to_model("test") for _ in range(3)), return_exceptions=True)
        self.assertEqual(results[0], "ok")
        self.assertTrue(all(isinstance(result, RuntimeError) for result in results[1:]))
        self.assertEqual(call.await_count, 1)

    async def test_calls_overlap(self):
        llm = main.BudgetedNearLlm()
        entered = 0
        all_entered = asyncio.Event()

        async def overlapping_call(prompt):
            nonlocal entered
            entered += 1
            if entered == 5:
                all_entered.set()
            await asyncio.wait_for(all_entered.wait(), timeout=1)
            return "ok"

        with MonetaryCostManager(1), patch.object(GeneralLlm, "_mockable_direct_call_to_model", side_effect=overlapping_call):
            results = await asyncio.gather(*(llm._mockable_direct_call_to_model("test") for _ in range(5)))
        self.assertEqual(results, ["ok"] * 5)
        self.assertFalse(llm._reservations)

    async def test_inflight_reservation_shared_across_instances_and_managers(self):
        first, second = main.BudgetedNearLlm(), main.BudgetedNearLlm()
        entered, release = asyncio.Event(), asyncio.Event()

        async def waiting_call(prompt):
            entered.set()
            await release.wait()
            return "ok"

        with MonetaryCostManager(1) as outer, MonetaryCostManager(first._estimate_max_cost("test")) as inner, patch.object(GeneralLlm, "_mockable_direct_call_to_model", side_effect=waiting_call) as call:
            task = asyncio.create_task(first._mockable_direct_call_to_model("test"))
            try:
                await asyncio.wait_for(entered.wait(), timeout=1)
                with self.assertRaisesRegex(RuntimeError, "LLM spending cap reached"):
                    await second._mockable_direct_call_to_model("test")
                self.assertEqual(outer.current_usage, 0)
                self.assertEqual(inner.current_usage, 0)
                self.assertEqual(call.await_count, 1)
            finally:
                release.set()
                await task
            self.assertEqual(await second._mockable_direct_call_to_model("test"), "ok")
        self.assertFalse(first._reservations)

    async def test_reservations_released_after_error_and_cancellation(self):
        llm = main.BudgetedNearLlm()
        for error in (ValueError("failure"), asyncio.CancelledError()):
            with MonetaryCostManager(llm._estimate_max_cost("test")), patch.object(GeneralLlm, "_mockable_direct_call_to_model", side_effect=[error, "ok"]):
                with self.assertRaises(type(error)):
                    await llm._mockable_direct_call_to_model("test")
                self.assertFalse(llm._reservations)
                self.assertEqual(await llm._mockable_direct_call_to_model("test"), "ok")
            self.assertFalse(llm._reservations)

    async def test_refusal_does_not_leak_partial_reservations(self):
        llm = main.BudgetedNearLlm()
        with MonetaryCostManager(1), MonetaryCostManager(1e-9), patch.object(GeneralLlm, "_mockable_direct_call_to_model", new_callable=AsyncMock) as call:
            with self.assertRaises(RuntimeError):
                await llm._mockable_direct_call_to_model("test")
            call.assert_not_awaited()
        self.assertFalse(llm._reservations)


if __name__ == "__main__":
    unittest.main()
