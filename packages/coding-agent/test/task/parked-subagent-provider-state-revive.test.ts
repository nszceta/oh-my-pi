/**
 * Parking a kept-alive subagent closes its live provider transports, while carrying any
 * dormant `retainClosedForRevive()` handles (such as a closed `AgyHost` holding its
 * on-disk conversation ownership) across in-process warm revives.
 */
import { expect, it, vi } from "bun:test";
import type { ProviderSessionState } from "@oh-my-pi/pi-ai";
import { createMockModel } from "@oh-my-pi/pi-ai/providers/mock";
import { ModelRegistry } from "@oh-my-pi/pi-coding-agent/config/model-registry";
import { AgentLifecycleManager } from "@oh-my-pi/pi-coding-agent/registry/agent-lifecycle";
import { AgentRegistry } from "@oh-my-pi/pi-coding-agent/registry/agent-registry";
import { runSubprocess } from "@oh-my-pi/pi-coding-agent/task/executor";
import { createInMemoryAuthStorage } from "../helpers/agent-session-setup";
import { localSession } from "../helpers/local-session";
import { quietWorkerSettings, useMockWorkspace } from "../helpers/Ucodingagen10";

const AGENT_ID = "WarmProviderCarry";
const MOCK_API_SOURCE = "test/parked-subagent-provider-state-revive";
const workspace = useMockWorkspace("omp-provider-state-revive-", MOCK_API_SOURCE, { headless: true });

it("carries retainClosedForRevive() handles across park and warm revive without carrying non-retaining states", async () => {
	const cwd = workspace.join("home", "work");
	const artifactsDir = workspace.join("artifacts");

	const authStorage = createInMemoryAuthStorage();
	authStorage.keys.setRuntime("mock", "test-key");
	const modelRegistry = new ModelRegistry(authStorage);
	const model = createMockModel({
		id: "mock-warm-carry",
		handler: () => ({
			content: [{ type: "toolCall", name: "yield", arguments: { type: "result", data: "done" } }],
		}),
	});
	const catalogAvailable = modelRegistry.getAvailable.bind(modelRegistry);
	vi.spyOn(modelRegistry, "getAvailable").mockImplementation(kind => [model, ...catalogAvailable(kind)]);
	vi.spyOn(modelRegistry, "awaitBackgroundRefresh").mockResolvedValue(undefined);

	try {
		const result = await runSubprocess({
			outputSchema: {},
			cwd,
			artifactsDir,
			agent: {
				name: "task",
				description: "test",
				systemPrompt: "test",
				tools: ["read"],
				source: "bundled",
			},
			task: "finish once",
			index: 0,
			id: AGENT_ID,
			modelOverride: `mock/${model.id}`,
			authStorage,
			modelRegistry,
			settings: quietWorkerSettings({ modelRoles: { default: `mock/${model.id}` } }),
			enableLsp: false,
			enableMCP: false,
			enableIrc: false,
		});
		expect(result.exitCode, JSON.stringify(result)).toBe(0);

		const handle = AgentRegistry.global().get(AGENT_ID)?.session;
		if (!handle) throw new Error("Expected a kept-alive subagent session");
		const live = localSession(handle);

		let retainClosedCount = 0;
		let ephemeralClosedCount = 0;
		const retainedState: ProviderSessionState = {
			close() {
				retainClosedCount++;
			},
			retainClosedForRevive() {
				return retainedState;
			},
		};
		const ephemeralState: ProviderSessionState = {
			close() {
				ephemeralClosedCount++;
			},
		};
		const key = `antigravity-acp:${live.sessionManager.getSessionId()}`;
		live.providerSessionState.set(key, retainedState);
		live.providerSessionState.set("ephemeral:test", ephemeralState);

		// First park -> warm revive closes both handles and restores only the retaining handle.
		await AgentLifecycleManager.global().park(AGENT_ID);
		expect(retainClosedCount).toBe(1);
		expect(ephemeralClosedCount).toBe(1);

		const revived1 = localSession(await AgentLifecycleManager.global().ensureLive(AGENT_ID));
		expect(revived1.providerSessionState.get(key)).toBe(retainedState);
		expect(revived1.providerSessionState.has("ephemeral:test")).toBe(false);

		// Second park -> warm revive continues carrying the same handle.
		await AgentLifecycleManager.global().park(AGENT_ID);
		expect(retainClosedCount).toBe(2);

		const revived2 = localSession(await AgentLifecycleManager.global().ensureLive(AGENT_ID));
		expect(revived2.providerSessionState.get(key)).toBe(retainedState);

		// Explicit freshSession() must not retain closed provider sessions.
		revived2.freshSession();
		expect(retainClosedCount).toBe(3);
		expect(revived2.takeRetainedClosedProviderSessions()).toBeUndefined();
	} finally {
		vi.restoreAllMocks();
		authStorage.close();
	}
}, 30_000);
