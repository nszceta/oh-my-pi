/**
 * What the executor does with a completion-probe estimate and with each
 * finished tool call: the estimate's percentage, stage and watch hint land on
 * the published `AgentProgress` (the wait/task rows and the job widget read
 * them), a probe that resolves after the terminal `yield` keeps the bar at 99%
 * and the stage unchanged, and every finished tool call reaches
 * `onToolResult` with its intent and result text (the task job's `tools`
 * widget source).
 */
import { afterEach, describe, expect, it, vi } from "bun:test";
import type { AssistantMessage, Model } from "@oh-my-pi/pi-ai";
import { buildModel } from "@oh-my-pi/pi-catalog/build";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import type { AgentSession, AgentSessionEvent } from "@oh-my-pi/pi-coding-agent/session/agent-session";
import { SessionManager } from "@oh-my-pi/pi-coding-agent/session/session-manager";
import * as probeModule from "@oh-my-pi/pi-coding-agent/task/completion-probe";
import { runSubprocess, type SubagentToolResult } from "@oh-my-pi/pi-coding-agent/task/executor";
import type { AgentProgress } from "@oh-my-pi/pi-coding-agent/task/task-details";
import type { AgentDefinition } from "@oh-my-pi/pi-coding-agent/task/types";
import { EventBus } from "@oh-my-pi/pi-coding-agent/utils/event-bus";
import { setInteractiveHost } from "@oh-my-pi/pi-utils";
import { childSessionDefaults, executorOptions, mockCreateAgentSession, sessionEvents } from "../helpers/Ucodingagen10";

const agent: AgentDefinition = { name: "task", description: "test", systemPrompt: "test", source: "bundled" };

/** A session double that replays `script` from `prompt()`; the executor reads only this subset. */
function scriptedSession(script: (emit: (event: AgentSessionEvent) => void) => Promise<void>): AgentSession {
	const { emit, subscribe } = sessionEvents();
	let aborted = false;
	const session = {
		...childSessionDefaults(["bash", "yield"]),
		subscribe,
		prompt: async () => {
			await script(emit);
			return true;
		},
		abort: async () => {
			aborted = true;
		},
		isAborted: () => aborted,
	};
	// Structural test double, as in executor-recent-output.test.ts.
	return session as unknown as AgentSession;
}

function toolPair(id: string, toolName: string, intent: string | undefined, text: string): AgentSessionEvent[] {
	return [
		{ type: "tool_execution_start", toolCallId: id, toolName, args: {}, intent },
		{
			type: "tool_execution_end",
			toolCallId: id,
			toolName,
			result: { content: [{ type: "text", text }] },
			isError: false,
		},
	] as AgentSessionEvent[];
}

const yieldEvents = [
	{ type: "tool_execution_start", toolCallId: "final-yield", toolName: "yield", args: {} },
	{
		type: "tool_execution_end",
		toolCallId: "final-yield",
		toolName: "yield",
		result: { content: [{ type: "text", text: "Result submitted." }], details: { status: "success", data: "ok" } },
		isError: false,
	},
] as AgentSessionEvent[];

describe("executor completion-probe stage and tool results", () => {
	afterEach(() => vi.restoreAllMocks());

	it("publishes stage/watch from the probe, holds 99% and the stage after yield, and reports tool results", async () => {
		let onEstimate: probeModule.CompletionProbeOptions["onEstimate"] | undefined;
		vi.spyOn(probeModule, "isCompletionProbeEnabled").mockReturnValue(true);
		vi.spyOn(probeModule, "startCompletionProbe").mockImplementation(options => {
			onEstimate = options.onEstimate;
		});
		const snapshots: AgentProgress[] = [];
		const toolResults: SubagentToolResult[] = [];
		const session = scriptedSession(async emit => {
			for (const event of toolPair("bench-1", "bash", "run the decoder bench", "BENCH tok_s=182\nBENCH tok_s=186"))
				emit(event);
			onEstimate?.(
				{ percent: 40, stage: "benchmarking the decoder", watch: "BENCH lines, tok_s higher is better" },
				0.01,
			);
			for (const event of yieldEvents) emit(event);
			// A probe that was in flight when the yield landed.
			onEstimate?.({ percent: 55, stage: "stale step", watch: "tok_s in bg_1 pipe:1" }, 0.02);
		});
		mockCreateAgentSession(session);

		const result = await runSubprocess(
			executorOptions("probe-stage", {
				agent,
				task: "bench the decoder",
				description: "probe stage",
				settings: Settings.isolated(),
				eventBus: new EventBus(),
				onProgress: progress => snapshots.push({ ...progress, recentTools: progress.recentTools.slice() }),
				onToolResult: entry => toolResults.push(entry),
			}),
		);

		expect(result.exitCode).toBe(0);
		const probed = snapshots.find(progress => progress.stage !== undefined);
		expect(probed).toMatchObject({
			completionPercent: 40,
			stage: "benchmarking the decoder",
			watch: "BENCH lines, tok_s higher is better",
		});
		const last = snapshots.at(-1);
		expect(last?.completionPercent).toBe(99);
		expect(last?.stage).toBe("benchmarking the decoder");
		expect(last?.watch).toBe("tok_s in bg_1 pipe:1");
		expect(toolResults).toEqual([
			{ tool: "bash", intent: "run the decoder bench", text: "BENCH tok_s=182\nBENCH tok_s=186", isError: false },
			{ tool: "yield", intent: undefined, text: "Result submitted.", isError: false },
		]);
	});

	it("skips completion probes for direct interactive antigravity-acp subagents while preserving non-ACP and opt-out behavior", async () => {
		const acpModel = buildModel({
			id: "gemini-4-neon",
			name: "Gemini 4 Neon",
			api: "antigravity-acp",
			provider: "antigravity-cli",
			reasoning: true,
			baseUrl: "https://example.invalid",
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 200_000,
			maxTokens: 16_384,
		});
		const standardModel = buildModel({
			id: "claude-sonnet-4-5",
			name: "Claude Sonnet 4.5",
			api: "anthropic-messages",
			provider: "anthropic",
			reasoning: true,
			baseUrl: "https://example.invalid",
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 200_000,
			maxTokens: 16_384,
		});

		const flushMicrotasks = async () => {
			for (let i = 0; i < 10; i++) await Promise.resolve();
		};

		async function runInteractiveSubagent(model: Model, completionProbeSetting: boolean) {
			const savedInteractive = setInteractiveHost(true);
			const sessionManager = SessionManager.inMemory();
			sessionManager.appendMessage({ role: "user", content: "Do work", timestamp: 1 });
			const { emit, subscribe } = sessionEvents();
			const promptStarted = Promise.withResolvers<void>();
			const releasePrompt = Promise.withResolvers<void>();
			const snapshots: AgentProgress[] = [];
			let aborted = false;
			const replyMessage: AssistantMessage = {
				role: "assistant",
				content: [{ type: "text", text: '{"pct": 40, "stage": "working"}' }],
				api: model.api,
				provider: model.provider,
				model: model.id,
				usage: {
					input: 100,
					output: 10,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 110,
					cost: { input: 0.01, output: 0.002, cacheRead: 0, cacheWrite: 0, total: 0.012 },
				},
				stopReason: "stop",
				timestamp: Date.now(),
			};
			const runEphemeralTurn = vi.fn(async (options: { onUsage?: (message: AssistantMessage) => void }) => {
				options.onUsage?.(replyMessage);
				return {
					replyText: '{"pct": 40, "stage": "working"}',
					assistantMessage: replyMessage,
					messages: [replyMessage],
				};
			});
			const session = {
				...childSessionDefaults(["bash", "yield"]),
				model,
				isStreaming: true,
				sessionManager,
				subscribe,
				runEphemeralTurn,
				prompt: async () => {
					promptStarted.resolve();
					await releasePrompt.promise;
					for (const event of yieldEvents) emit(event);
					return true;
				},
				abort: async () => {
					aborted = true;
				},
				isAborted: () => aborted,
			} as unknown as AgentSession;

			const scheduledDelays: number[] = [];
			vi.useFakeTimers();
			const originalSetTimeout = globalThis.setTimeout;
			const setTimeoutSpy = vi.spyOn(globalThis, "setTimeout").mockImplementation(((
				callback: Parameters<typeof setTimeout>[0],
				delay?: number,
				...args: unknown[]
			) => {
				if (typeof delay === "number") scheduledDelays.push(delay);
				return originalSetTimeout(callback, delay, ...args);
			}) as typeof setTimeout);
			const startProbeSpy = vi.spyOn(probeModule, "startCompletionProbe");
			mockCreateAgentSession(session);

			try {
				const runPromise = runSubprocess(
					executorOptions(`probe-${model.api}-${String(completionProbeSetting)}`, {
						agent,
						task: "long running work",
						description: "probe guard",
						taskDepth: 0,
						settings: Settings.isolated({ "task.completionProbe": completionProbeSetting }),
						eventBus: new EventBus(),
						onProgress: progress => snapshots.push({ ...progress, recentTools: progress.recentTools.slice() }),
					}),
				);
				await promptStarted.promise;
				const probeTimersScheduled = scheduledDelays.filter(delay => delay >= 2 * 60_000);
				vi.advanceTimersByTime(2 * 60_000 + 1_000);
				await flushMicrotasks();
				releasePrompt.resolve();
				const result = await runPromise;
				const probeUsageRows = sessionManager
					.getEntries()
					.filter(entry => entry.type === "model_usage" && entry.purpose === "task-completion-probe");
				return {
					result,
					startProbeCalls: startProbeSpy.mock.calls.length,
					ephemeralTurnCalls: runEphemeralTurn.mock.calls.length,
					probeTimersScheduled,
					probeUsageRows,
					snapshots,
				};
			} finally {
				releasePrompt.resolve();
				setTimeoutSpy.mockRestore();
				vi.useRealTimers();
				vi.restoreAllMocks();
				setInteractiveHost(savedInteractive);
				await sessionManager.close();
			}
		}

		// Direct interactive antigravity-acp subagent with task.completionProbe=true: no probe runs.
		const acpRun = await runInteractiveSubagent(acpModel, true);
		expect(acpRun.result.exitCode).toBe(0);
		expect(acpRun.startProbeCalls).toBe(0);
		expect(acpRun.probeTimersScheduled).toEqual([]);
		expect(acpRun.ephemeralTurnCalls).toBe(0);
		expect(acpRun.probeUsageRows).toHaveLength(0);
		expect(acpRun.snapshots.at(-1)?.completionPercent).toBeUndefined();

		// Same setup with a non-antigravity-acp model and task.completionProbe=true: probe still runs.
		const standardRun = await runInteractiveSubagent(standardModel, true);
		expect(standardRun.result.exitCode).toBe(0);
		expect(standardRun.startProbeCalls).toBe(1);
		expect(standardRun.probeTimersScheduled).toEqual([2 * 60_000]);
		expect(standardRun.ephemeralTurnCalls).toBe(1);
		expect(standardRun.probeUsageRows).toHaveLength(1);
		expect(standardRun.snapshots.some(progress => progress.completionPercent === 40)).toBe(true);
		expect(standardRun.snapshots.at(-1)?.completionPercent).toBe(99);

		// Same setup with task.completionProbe=false: probes remain disabled.
		const disabledRun = await runInteractiveSubagent(standardModel, false);
		expect(disabledRun.result.exitCode).toBe(0);
		expect(disabledRun.startProbeCalls).toBe(0);
		expect(disabledRun.probeTimersScheduled).toEqual([]);
		expect(disabledRun.ephemeralTurnCalls).toBe(0);
		expect(disabledRun.probeUsageRows).toHaveLength(0);
		expect(disabledRun.snapshots.at(-1)?.completionPercent).toBeUndefined();
	});
});
