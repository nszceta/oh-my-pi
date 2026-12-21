/**
 * Antigravity CLI provider: one stateful ACP conversation spans multiple omp
 * stream calls. An MCP request parks at each tool boundary until the next
 * stream call supplies its result. Authentication is staged into an isolated
 * agy credential directory; inference always runs through the official CLI.
 */
import * as path from "node:path";
import type { StandardEffort } from "@oh-my-pi/pi-catalog/effort";
import { logger } from "@oh-my-pi/pi-utils";
import * as AIError from "../error";
import type {
	Context,
	Model,
	ProviderSessionState,
	SimpleStreamOptions,
	StreamFunction,
	StreamOptions,
} from "../types";
import { AssistantMessageEventStream } from "../utils/event-stream";
import { agyGeminiDir } from "./antigravity-cli/binary";
import { sweepConversations } from "./antigravity-cli/conversation-store";
import { agyCredentialKey, agyCredentialVersion, stageAgyCredentials } from "./antigravity-cli/credentials";
import { AgyHost, agyToolsKey } from "./antigravity-cli/host";
import { StepWriter } from "./antigravity-cli/step-writer";

/** Per-request settings supported by the ACP transport. */
export interface AntigravityCliOptions extends StreamOptions {
	/** Selected model's native `thought_level`. */
	reasoning?: StandardEffort;
}

interface RetainedHost {
	host: AgyHost;
	idle?: NodeJS.Timeout;
	/** When the host first started waiting with an unresolved turn; bounded by MAX_PENDING_MS. */
	idleSince?: number;
}

interface PooledOneShotHost {
	host: AgyHost;
	account: string;
	idle: NodeJS.Timeout;
}

const implicitSessions = new Map<string, RetainedHost>();
const oneShotPool = new Map<string, PooledOneShotHost[]>();
const pooledOneShotMaps = new WeakSet<Map<string, ProviderSessionState>>();
const pooledHostAccounts = new WeakMap<AgyHost, string>();
let exitHookRegistered = false;

const IDLE_MS = 5 * 60_000;
const ONE_SHOT_POOL_IDLE_MS = 2 * 60_000;
const MAX_POOLED_ONE_SHOT_PER_ACCOUNT = 2;
// Abandoned tool boundaries otherwise reschedule retirement forever.
const MAX_PENDING_MS = 30 * 60_000;

function ensureExitCleanupHook(): void {
	if (exitHookRegistered) return;
	exitHookRegistered = true;
	process.once("exit", () => {
		for (const entries of oneShotPool.values()) {
			for (const entry of entries) {
				clearTimeout(entry.idle);
				entry.host.close();
			}
		}
		oneShotPool.clear();
	});
}

function checkoutOneShotHost(
	account: string,
	cwd: string,
	toolsKey: string,
	credentialVersion: string | undefined,
): AgyHost {
	const entries = oneShotPool.get(account);
	if (entries && entries.length > 0) {
		let index = entries.findIndex(entry => entry.host.matchesWarmProcess(cwd, toolsKey, credentialVersion));
		if (index < 0) index = entries.length - 1;
		const [entry] = entries.splice(index, 1);
		if (entries.length === 0) oneShotPool.delete(account);
		if (entry) {
			clearTimeout(entry.idle);
			pooledHostAccounts.set(entry.host, account);
			return entry.host;
		}
	}
	const host = new AgyHost();
	pooledHostAccounts.set(host, account);
	return host;
}

async function returnOneShotHost(account: string, host: AgyHost): Promise<void> {
	const recycled = await host.recycle();
	if (!recycled) {
		await host.dispose().catch(() => host.close());
		return;
	}
	ensureExitCleanupHook();
	const entries = oneShotPool.get(account) ?? [];
	const entry: PooledOneShotHost = {
		host,
		account,
		idle: setTimeout(() => {
			const bucket = oneShotPool.get(account);
			if (!bucket) return;
			const idx = bucket.indexOf(entry);
			if (idx >= 0) bucket.splice(idx, 1);
			if (bucket.length === 0) oneShotPool.delete(account);
			void entry.host.dispose().catch(() => entry.host.close());
		}, ONE_SHOT_POOL_IDLE_MS),
	};
	entry.idle.unref();
	entries.push(entry);
	const evicted: PooledOneShotHost[] = [];
	while (entries.length > MAX_POOLED_ONE_SHOT_PER_ACCOUNT) {
		const oldest = entries.shift();
		if (oldest) {
			clearTimeout(oldest.idle);
			evicted.push(oldest);
		}
	}
	oneShotPool.set(account, entries);
	if (evicted.length > 0) {
		await Promise.allSettled(evicted.map(item => item.host.dispose().catch(() => item.host.close())));
	}
}

/** Dispose all idle pooled one-shot `AgyHost` instances (for clean shutdown and deterministic tests). */
export async function drainAntigravityOneShotPool(): Promise<void> {
	const all: PooledOneShotHost[] = [];
	for (const entries of oneShotPool.values()) {
		for (const entry of entries) {
			clearTimeout(entry.idle);
			all.push(entry);
		}
	}
	oneShotPool.clear();
	await Promise.allSettled(all.map(entry => entry.host.dispose().catch(() => entry.host.close())));
}

/**
 * Runs an isolated one-shot completion on `antigravity-acp` with a dedicated per-call
 * `providerSessionState` and unique `sessionId`, recycling the warm `agy acp` subprocess
 * back into the bounded one-shot pool on clean completion instead of respawning per call.
 * Non-`antigravity-acp` models pass `fallback` session overrides through unchanged.
 */
export async function withIsolatedAntigravitySession<T>(
	model: Model,
	prefix: string,
	fallback: Pick<SimpleStreamOptions, "sessionId" | "providerSessionState"> | undefined,
	run: (sessionOverrides: Pick<SimpleStreamOptions, "sessionId" | "providerSessionState">) => Promise<T>,
): Promise<T> {
	if (model.api !== "antigravity-acp") {
		return run({
			sessionId: fallback?.sessionId,
			providerSessionState: fallback?.providerSessionState,
		});
	}
	const providerSessionState = new Map<string, ProviderSessionState>();
	pooledOneShotMaps.add(providerSessionState);
	const isolatedSessionId = `${prefix}:${crypto.randomUUID()}`;
	try {
		return await run({
			sessionId: isolatedSessionId,
			providerSessionState,
		});
	} finally {
		pooledOneShotMaps.delete(providerSessionState);
		await Promise.allSettled(
			[...providerSessionState.values()].map(async state => {
				if (state instanceof AgyHost) {
					const account = pooledHostAccounts.get(state);
					if (account) {
						await returnOneShotHost(account, state);
						return;
					}
					await state.dispose().catch(() => state.close());
					return;
				}
				if (state.releaseSession) await state.releaseSession(isolatedSessionId);
				else state.close();
			}),
		);
	}
}

/** One host per session: an account rotation moves its conversation along instead of reseeding it. */
function sessionKey(sessionId: string): string {
	return `antigravity-acp:${sessionId}`;
}

/** Fingerprints of messages already held by this session's active Antigravity conversation. */
export function antigravityCliReplayedDigests(
	model: Model | undefined,
	sessions: ReadonlyMap<string, ProviderSessionState>,
	sessionId: string,
): ReadonlySet<string> | undefined {
	if (model?.api !== "antigravity-acp") return undefined;
	const state = sessions.get(sessionKey(sessionId));
	return state instanceof AgyHost ? state.replayedDigests() : undefined;
}

/**
 * True when the live `antigravity-acp` host for `sessionId` can accept a direct turn without
 * colliding with an active step, draining interruption, or queued sibling tool calls (or when no
 * host is active yet).
 */
export function antigravityCliCanReuseLiveSession(
	model: Model | undefined,
	sessions: ReadonlyMap<string, ProviderSessionState> | undefined,
	sessionId: string,
): boolean {
	if (model?.api !== "antigravity-acp") return false;
	const state = sessions?.get(sessionKey(sessionId));
	return state instanceof AgyHost ? state.canAcceptLiveTurn : true;
}

/** Streams one assistant step while retaining agy's unfinished turn across tool results. */
export const streamAntigravityCli: StreamFunction<"antigravity-acp"> = (
	model: Model<"antigravity-acp">,
	context: Context,
	options: AntigravityCliOptions,
): AssistantMessageEventStream => {
	const stream = new AssistantMessageEventStream();
	const writer = new StepWriter(model, stream);
	void runStep(model, context, options, writer).catch(async error => {
		writer.fail(
			await AIError.finalize(error, {
				api: model.api,
				provider: model.provider,
				model: model.id,
				signal: options.signal,
			}),
		);
	});
	return stream;
};

async function runStep(
	model: Model<"antigravity-acp">,
	context: Context,
	options: AntigravityCliOptions,
	writer: StepWriter,
): Promise<void> {
	options.signal?.throwIfAborted();
	if (!options.apiKey) throw new Error("Antigravity CLI requires sign-in. Run /login antigravity-cli.");
	const root = agyGeminiDir();
	sweepConversations(root).catch(error =>
		logger.debug("Antigravity CLI conversation sweep failed", { error: String(error) }),
	);
	const account = agyCredentialKey(options.apiKey);
	const directory = path.join(root, account);
	await stageAgyCredentials(options.apiKey, directory);
	const stepOptions = {
		geminiDir: directory,
		sessionId: options.sessionId,
		cwd: options.cwd,
		reasoning: options.reasoning,
		signal: options.signal,
		credentialVersion: agyCredentialVersion(options.apiKey),
		sandbox: options.agySandbox,
		saveArtifact: options.agySaveArtifact,
	};
	const sessions = options.providerSessionState;
	const key = sessionKey(options.sessionId ?? "default");
	const cwd = stepOptions.cwd ?? process.cwd();
	if (sessions) {
		const existing = sessions.get(key);
		const host =
			existing instanceof AgyHost
				? existing
				: pooledOneShotMaps.has(sessions)
					? checkoutOneShotHost(account, cwd, agyToolsKey(context.tools), stepOptions.credentialVersion)
					: new AgyHost();
		if (host !== existing) sessions.set(key, host);
		await host.step(model, context, stepOptions, writer);
		return;
	}

	// SDK callers may omit a session-state map. A stable session id owns the
	// host; otherwise the native conversation recorded on the last assistant
	// step identifies the parked turn. This never requires a caller-visible key.
	const latest = context.messages.findLast(message => message.role === "assistant");
	const payload = latest?.role === "assistant" ? latest.providerPayload : undefined;
	let implicitKey = options.sessionId ? key : undefined;
	if (!implicitKey && payload?.type === "antigravityCli") {
		for (const [candidate, entry] of implicitSessions) {
			if (entry.host.conversationId === payload.conversationId) {
				implicitKey = candidate;
				break;
			}
		}
	}
	const isEphemeralOneShot = implicitKey === undefined;
	implicitKey ??= `request:${crypto.randomUUID()}`;
	const retained = implicitSessions.get(implicitKey);
	clearTimeout(retained?.idle);
	delete retained?.idleSince;
	const host =
		retained?.host ??
		(isEphemeralOneShot
			? checkoutOneShotHost(account, cwd, agyToolsKey(context.tools), stepOptions.credentialVersion)
			: new AgyHost());
	const entry = retained ?? { host };
	// Register before publishing any terminal event: callers can immediately
	// start the next stream when toolUse resolves, before our finally runs.
	implicitSessions.set(implicitKey, entry);
	try {
		await host.step(model, context, stepOptions, writer);
	} finally {
		if (host.hasPendingTurn || options.sessionId) {
			retireWhenIdle(implicitKey, entry);
		} else {
			implicitSessions.delete(implicitKey);
			await returnOneShotHost(account, host);
		}
	}
}

function retireWhenIdle(key: string, entry: RetainedHost): void {
	const idleSince = (entry.idleSince ??= Date.now());
	entry.idle = setTimeout(() => {
		if (implicitSessions.get(key) !== entry) return;
		if (entry.host.hasPendingTurn && Date.now() - idleSince < MAX_PENDING_MS) {
			retireWhenIdle(key, entry);
			return;
		}
		entry.host.close();
		implicitSessions.delete(key);
	}, IDLE_MS);
	entry.idle.unref();
}
