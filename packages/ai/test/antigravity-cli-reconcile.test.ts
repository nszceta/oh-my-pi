import { describe, expect, it } from "bun:test";
import { isContextOverflow } from "@oh-my-pi/pi-ai/error";
import {
	blockBytes,
	chunkInputBlocks,
	ledgerEntries,
	planTurn,
	REPLAY_TOOL_CALL_ARGS_MAX_BYTES,
	REPLAY_TOOL_CALL_FIELD_MAX_BYTES,
	replayPrompts,
	toolResultDelivery,
	transcriptDigest,
} from "@oh-my-pi/pi-ai/providers/antigravity-cli/reconcile";
import { PROVIDER_IMAGE_OMISSION_TEXT } from "@oh-my-pi/pi-ai/images/shared";
import type {
	AntigravityCliToolCall,
	AssistantMessage,
	ImageContent,
	Message,
	TextContent,
	ToolCall,
	UserMessage,
} from "@oh-my-pi/pi-ai/types";
import type { ContentBlock } from "@oh-my-pi/pi-utils/acp";
import { assistantMessage, toolResultMessage } from "./helpers/uai2";

function user(content: string | (TextContent | ImageContent)[]): UserMessage {
	return { role: "user", content, timestamp: 0 };
}

function img(data: string): ImageContent {
	return { type: "image", data, mimeType: "image/png" };
}

/** A finished agy turn: read a file, then answer. */
function turn(): Message[] {
	return [
		user("check foo"),
		assistantMessage([{ type: "toolCall", id: "agy_1", name: "read", arguments: { path: "foo" } }]),
		toolResultMessage("agy_1", "x".repeat(200)),
		assistantMessage([{ type: "text", text: "done" }], { stopReason: "stop" }),
	];
}

describe("antigravity-cli planTurn", () => {
	it("resumes the live conversation after omp prunes a tool result agy already received", () => {
		const messages = turn();
		const ledger = { entries: ledgerEntries(messages) };
		messages[2] = toolResultMessage("agy_1", "[Uneventful result elided]", { prunedAt: 1 });
		const next = user("commit and push the changes");

		expect(planTurn([...messages, next], ledger)).toEqual({ kind: "resume", toolResult: undefined, input: [next] });
	});

	it("reseeds when a tool result changes without being pruned or a pruned result belongs to another call", () => {
		const rewritten = turn();
		const ledger = { entries: ledgerEntries(rewritten) };
		rewritten[2] = toolResultMessage("agy_1", "different output");
		expect(planTurn([...rewritten, user("next")], ledger).kind).toBe("fresh");

		const foreign = turn();
		foreign[2] = toolResultMessage("agy_2", "[Uneventful result elided]", { prunedAt: 1 });
		expect(planTurn([...foreign, user("next")], ledger).kind).toBe("fresh");
	});

	it("resumes after shaking assistant text and thinking while clamping a user image", () => {
		const fence = "```ts\nconst oldSource = true;\n```";
		const answer = assistantMessage(
			[
				{ type: "thinking", thinking: "old reasoning" },
				{ type: "text", text: `Original answer\n${fence}\nKeep this` },
			],
			{ stopReason: "stop" },
		);
		const messages = [user([{ type: "text", text: `Analyze\n${fence}` }, img("A")]), answer];
		const ledger = { entries: ledgerEntries(messages) };
		const next = user("latest request");
		const reduced = user([
			{ type: "text", text: "Analyze\n[shaken ~10 tokens]" },
			{ type: "text", text: "[1 image omitted: provider image limit]" },
		]);
		const shaken = assistantMessage([{ type: "text", text: "Original answer\n[shaken ~10 tokens]\nKeep this" }]);
		expect(planTurn([reduced, shaken, next], ledger)).toEqual({
			kind: "resume",
			toolResult: undefined,
			input: [next],
		});
	});

	it("reseeds if a shake placeholder conceals an edit to non-eligible text", () => {
		const messages = [user("Please keep this instruction"), ...turn().slice(1)];
		const ledger = { entries: ledgerEntries(messages) };
		messages[0] = user("[shaken ~20 tokens]");
		expect(planTurn([...messages, user("next")], ledger).kind).toBe("fresh");
	});

	it("reseeds when dropping thinking also changes a tool call", () => {
		const call = { type: "toolCall" as const, id: "agy_1", name: "read", arguments: { path: "foo" } };
		const messages = [user("check foo"), assistantMessage([{ type: "thinking", thinking: "old" }, call])];
		const ledger = { entries: ledgerEntries(messages), pendingToolCallId: call.id };
		const result = toolResultMessage(call.id);
		const edited = assistantMessage([{ ...call, arguments: { path: "bar" } }]);
		expect(planTurn([messages[0], edited, result], ledger).kind).toBe("fresh");
	});

	it("resumes across multi-step, reminder-prefixed image-only, and stacked count+byte clamps", () => {
		const reminder = { type: "text" as const, text: "<system-reminder>Today: 2026-12-05</system-reminder>" };
		const messages: Message[] = [
			user([reminder, img("D")]),
			assistantMessage([{ type: "text", text: "ok0" }], { stopReason: "stop" }),
			user([{ type: "text", text: "compare" }, img("A"), img("B"), img("C")]),
			assistantMessage([{ type: "text", text: "ok" }], { stopReason: "stop" }),
		];
		const ledger1 = { entries: ledgerEntries(messages) };
		messages[0] = user([reminder, { type: "text", text: "[image omitted: provider image limit]" }]);
		messages[2] = user([
			{ type: "text", text: "compare" },
			img("C"),
			{ type: "text", text: "[1 image omitted: provider image limit]" },
			{ type: "text", text: "[1 image omitted: provider image limit]" },
		]);
		const next1 = user("step 1");
		expect(planTurn([...messages, next1], ledger1)).toEqual({
			kind: "resume",
			toolResult: undefined,
			input: [next1],
		});

		const ledger2 = { entries: ledgerEntries([...messages, next1]) };
		messages[2] = user([
			{ type: "text", text: "compare" },
			{ type: "text", text: "[3 images omitted: provider image limit]" },
		]);
		const next2 = user("step 2");
		expect(planTurn([...messages, next1, next2], ledger2)).toEqual({
			kind: "resume",
			toolResult: undefined,
			input: [next2],
		});
	});

	it.each<[string, (TextContent | ImageContent)[]]>([
		[
			"text changed",
			[
				{ type: "text", text: "edited" },
				img("A"),
				{ type: "text", text: "after" },
				{ type: "text", text: "[1 image omitted: provider image limit]" },
			],
		],
		[
			"image swapped",
			[
				{ type: "text", text: "before" },
				img("OTHER"),
				{ type: "text", text: "after" },
				{ type: "text", text: "[1 image omitted: provider image limit]" },
			],
		],
		[
			"image moved across text",
			[
				{ type: "text", text: "before" },
				img("B"),
				{ type: "text", text: "after" },
				{ type: "text", text: "[1 image omitted: provider image limit]" },
			],
		],
		["unlabelled drop", [{ type: "text", text: "before" }, img("A"), { type: "text", text: "after" }]],
	])("reseeds on %s", (_label, replacement) => {
		const messages: Message[] = [
			user([{ type: "text", text: "before" }, img("A"), { type: "text", text: "after" }, img("B")]),
			assistantMessage([{ type: "text", text: "ok" }], { stopReason: "stop" }),
		];
		const ledger = { entries: ledgerEntries(messages) };
		messages[0] = user(replacement);
		expect(planTurn([...messages, user("next")], ledger).kind).toBe("fresh");
	});

	it("restores from a checkpoint when earlier tool results were pruned, images omitted, text shaken, or thinking dropped", () => {
		const fence = "```ts\nconst oldSource = true;\n```";
		const compacted = "```ts\nconst oldSource = true;\n```\n[… 12 lines compacted (~40 tokens)]";
		const priorAssistant = assistantMessage(
			[
				{ type: "thinking", thinking: "prior provider reasoning" },
				{ type: "text", text: `Prior summary\n${fence}\nKeep this` },
			],
			{ stopReason: "stop" },
		);
		const toolStep = assistantMessage(
			[{ type: "toolCall", id: "agy_1", name: "read", arguments: { path: "foo.ts" } }],
			{ api: "antigravity-acp", provider: "antigravity-cli" },
		);
		const finalBase = assistantMessage([{ type: "text", text: "done" }], {
			api: "antigravity-acp",
			provider: "antigravity-cli",
			stopReason: "stop",
		});
		const original: Message[] = [
			user([{ type: "text", text: `Analyze\n${fence}` }, img("A")]),
			priorAssistant,
			user([{ type: "text", text: `Inspect\n${fence}` }, img("B"), img("C")]),
			toolStep,
			toolResultMessage("agy_1", "x".repeat(200)),
			finalBase,
		];
		const checkpoint = { steps: 10, generations: 4, executions: 1 };
		const digest = transcriptDigest(original);
		const checkpointed: AssistantMessage = {
			...finalBase,
			providerPayload: { type: "antigravityCli", conversationId: "conv-restore", digest, checkpoint },
		};
		const next = user("continue after restart");

		const restoredMessages: Message[] = [
			user([
				{ type: "text", text: "Analyze\n[shaken ~10 tokens]" },
				{ type: "text", text: PROVIDER_IMAGE_OMISSION_TEXT },
			]),
			assistantMessage([{ type: "text", text: "Prior summary\n[shaken ~10 tokens]\nKeep this" }], {
				stopReason: "stop",
			}),
			user([
				{ type: "text", text: `Inspect\n${compacted}` },
				{ type: "text", text: "[2 images omitted: provider image limit]" },
			]),
			toolStep,
			toolResultMessage("agy_1", "[Uneventful result elided]", { prunedAt: 1234 }),
			checkpointed,
			next,
		];

		expect(planTurn(restoredMessages, undefined)).toEqual({
			kind: "restore",
			conversationId: "conv-restore",
			digest,
			checkpoint,
			replay: [next],
		});
	});

	it("rejects checkpoint restore when an earlier user message, assistant message, or tool call sequence was rewritten", () => {
		const checkpoint = { steps: 10, generations: 4, executions: 1 };
		const build = () => {
			const priorAssistant = assistantMessage([{ type: "text", text: "earlier reply" }], { stopReason: "stop" });
			const toolStep = assistantMessage(
				[{ type: "toolCall", id: "agy_1", name: "read", arguments: { path: "foo.ts" } }],
				{ api: "antigravity-acp", provider: "antigravity-cli" },
			);
			const finalBase = assistantMessage([{ type: "text", text: "done" }], {
				api: "antigravity-acp",
				provider: "antigravity-cli",
				stopReason: "stop",
			});
			const base: Message[] = [
				user("Please keep this instruction"),
				priorAssistant,
				user("check foo"),
				toolStep,
				toolResultMessage("agy_1", "contents"),
				finalBase,
			];
			const digest = transcriptDigest(base);
			base[5] = {
				...finalBase,
				providerPayload: { type: "antigravityCli", conversationId: "conv-restore", digest, checkpoint },
			};
			return base;
		};

		const editedUser = build();
		editedUser[0] = user("Edited instruction");
		expect(planTurn([...editedUser, user("next")], undefined).kind).toBe("fresh");

		const fakeShakenUser = build();
		fakeShakenUser[0] = user("[shaken ~20 tokens]");
		expect(planTurn([...fakeShakenUser, user("next")], undefined).kind).toBe("fresh");

		const editedAssistant = build();
		editedAssistant[1] = assistantMessage([{ type: "text", text: "rewritten reply" }], { stopReason: "stop" });
		expect(planTurn([...editedAssistant, user("next")], undefined).kind).toBe("fresh");

		const editedToolCall = build();
		editedToolCall[3] = assistantMessage(
			[{ type: "toolCall", id: "agy_1", name: "write", arguments: { path: "foo.ts" } }],
			{ api: "antigravity-acp", provider: "antigravity-cli" },
		);
		expect(planTurn([...editedToolCall, user("next")], undefined).kind).toBe("fresh");

		const editedToolResultId = build();
		editedToolResultId[4] = toolResultMessage("agy_2", "[Uneventful result elided]", { prunedAt: 1 });
		expect(planTurn([...editedToolResultId, user("next")], undefined).kind).toBe("fresh");
	});
});

/** An agy step that ran `toolCall`, recording the call as agy made it when it differs. */
function agyStep(toolCall: ToolCall, call?: AntigravityCliToolCall): AssistantMessage {
	return assistantMessage([toolCall], {
		api: "antigravity-acp",
		provider: "antigravity-cli",
		providerPayload: { type: "antigravityCli", conversationId: "conv", digest: "d", ...(call ? { call } : {}) },
	});
}

/** Tool calls and results as replayed to agy: `[tag, id, name, arguments-or-undefined]`. */
function replayedTools(blocks: readonly ContentBlock[]): unknown[][] {
	return blocks.flatMap(block => {
		const tag =
			block.type === "text"
				? /^<(tool_call|tool_result) id=("[^"]*") name=("[^"]*")[^>]*>(?:(.*)<\/tool_call>)?$/s.exec(block.text)
				: null;
		if (!tag) return [];
		const [, kind, id, name, args] = tag;
		return [[kind, JSON.parse(id!), JSON.parse(name!), args === undefined ? undefined : JSON.parse(args)]];
	});
}

function expectContextOverflow(run: () => unknown): void {
	let caught: unknown;
	try {
		run();
	} catch (error) {
		caught = error;
	}
	expect(caught).toBeInstanceOf(Error);
	expect(isContextOverflow({ stopReason: "error", errorMessage: (caught as Error).message })).toBe(true);
}

describe("antigravity-cli replayPrompts", () => {
	it("shows agy the tool names and arguments it called, not the omp tools they ran as", () => {
		const agyCall = { name: "read_file", arguments: { AbsolutePath: "/repo/foo.ts", StartLine: 1, EndLine: 5 } };
		const prompts = replayPrompts([
			user("check foo"),
			agyStep({ type: "toolCall", id: "agy_1", name: "read", arguments: { path: "/repo/foo.ts:1-5" } }, agyCall),
			toolResultMessage("agy_1", "contents"),
			// A passthrough tool records no agy form; its omp name and arguments are what agy saw.
			agyStep({ type: "toolCall", id: "agy_2", name: "todo", arguments: { items: ["a"] } }),
			toolResultMessage("agy_2", "ok", { toolName: "todo" }),
			assistantMessage([{ type: "text", text: "done" }], { api: "antigravity-acp", stopReason: "stop" }),
			user("commit"),
			user([{ type: "text", text: "and push" }]),
		]);

		expect(prompts).toHaveLength(1);
		const blocks = prompts[0]!;
		expect(replayedTools(blocks)).toEqual([
			["tool_call", "agy_1", "read_file", agyCall.arguments],
			["tool_result", "agy_1", "read_file", undefined],
			["tool_call", "agy_2", "todo", { items: ["a"] }],
			["tool_result", "agy_2", "todo", undefined],
		]);
		// The new request goes to agy as its own input, after the replayed history.
		expect(blocks.slice(-2)).toEqual([
			{ type: "text", text: "commit" },
			{ type: "text", text: "and push" },
		]);
		expect(blocks.some(block => block.type === "text" && block.text.includes("<system-reminder>"))).toBe(false);
	});

	it("splits oversized transcripts losslessly across chunks while preserving UTF-8 boundaries and images", () => {
		const chunkBytes = 1_600;
		const largeToolOutput = Array.from(
			{ length: 300 },
			(_, i) => `row-${String(i).padStart(3, "0")}: ${"v".repeat(60)}`,
		).join("\n");
		// No newlines so the splitter must break strictly on UTF-8 code-point boundaries.
		const multibyteText = "日本語🚀🎉αβγ".repeat(250);
		const messages: Message[] = [
			user([{ type: "text", text: "inspect" }, img("IMG_A")]),
			agyStep({ type: "toolCall", id: "agy_1", name: "read", arguments: { path: "big.txt" } }),
			toolResultMessage("agy_1", largeToolOutput),
			assistantMessage([{ type: "text", text: multibyteText }], { api: "antigravity-acp", stopReason: "stop" }),
			user([{ type: "text", text: "follow up" }, img("IMG_B")]),
		];

		const prompts = replayPrompts(messages, { chunkBytes });
		expect(prompts.length).toBeGreaterThan(2);

		for (const chunk of prompts) {
			expect(blockBytes(chunk)).toBeLessThanOrEqual(chunkBytes);
			for (const block of chunk) {
				if (block.type === "text") expect(block.text).not.toContain("\uFFFD");
			}
		}

		for (const leading of prompts.slice(0, -1)) {
			const header = leading[0];
			expect(header?.type).toBe("text");
			expect(header?.type === "text" ? header.text : "").toContain('Reply only with "OK"');
		}

		const finalChunk = prompts.at(-1)!;
		const finalHeader = finalChunk[0];
		expect(finalHeader?.type).toBe("text");
		expect(finalHeader?.type === "text" ? finalHeader.text : "").not.toContain('Reply only with "OK"');
		expect(finalChunk.some(block => block.type === "text" && block.text === "## End of earlier conversation")).toBe(
			true,
		);
		expect(finalChunk.slice(-2)).toEqual([
			{ type: "text", text: "follow up" },
			{ type: "image", data: "IMG_B", mimeType: "image/png" },
		]);

		// Reassemble non-header text across chunks and verify exact verbatim preservation.
		const bodyText = prompts
			.flatMap(chunk => chunk.slice(1))
			.filter((block): block is Extract<ContentBlock, { type: "text" }> => block.type === "text")
			.map(block => block.text)
			.join("");
		expect(bodyText).toContain(largeToolOutput);
		expect(bodyText).toContain(multibyteText);

		const images = prompts
			.flatMap(chunk => chunk)
			.filter((block): block is Extract<ContentBlock, { type: "image" }> => block.type === "image");
		expect(images).toEqual([
			{ type: "image", data: "IMG_A", mimeType: "image/png" },
			{ type: "image", data: "IMG_B", mimeType: "image/png" },
		]);
	});

	it("asks agy to resume the running turn after the final history chunk when trailing input is empty", () => {
		const chunkBytes = 1_600;
		const messages: Message[] = [
			user("start"),
			agyStep({ type: "toolCall", id: "agy_1", name: "read", arguments: { path: "notes.txt" } }),
			toolResultMessage("agy_1", "a".repeat(3_500)),
			assistantMessage([{ type: "text", text: "finished" }], { api: "antigravity-acp", stopReason: "stop" }),
		];

		const prompts = replayPrompts(messages, { chunkBytes });
		expect(prompts.length).toBeGreaterThan(1);
		for (const chunk of prompts) {
			expect(blockBytes(chunk)).toBeLessThanOrEqual(chunkBytes);
		}
		for (const leading of prompts.slice(0, -1)) {
			const header = leading[0];
			expect(header?.type === "text" ? header.text : "").toContain('Reply only with "OK"');
		}
		const finalChunk = prompts.at(-1)!;
		const finalHeader = finalChunk[0];
		expect(finalHeader?.type).toBe("text");
		if (finalHeader?.type === "text") {
			expect(finalHeader.text).not.toContain('Reply only with "OK"');
			expect(finalHeader.text).toContain("Final part of the earlier conversation");
		}
		expect(finalChunk.at(-2)).toEqual({ type: "text", text: "## End of earlier conversation" });
		const resume = finalChunk.at(-1);
		expect(resume?.type === "text" && resume.text).toContain("latest user request in the checkpoint");
	});

	it("splits standalone oversized user input via chunkInputBlocks with part headers and zero byte loss", () => {
		const chunkBytes = 1_600;
		const oversizedText = "αβγ🚀payload-".repeat(320);
		const input: ContentBlock[] = [
			{ type: "text", text: oversizedText },
			{ type: "image", data: "IMG_C", mimeType: "image/png" },
		];

		const parts = chunkInputBlocks(input, { chunkBytes });
		expect(parts.length).toBeGreaterThan(1);

		for (let i = 0; i < parts.length; i++) {
			const part = parts[i]!;
			expect(blockBytes(part)).toBeLessThanOrEqual(chunkBytes);
			const header = part[0];
			expect(header?.type).toBe("text");
			const headerText = header?.type === "text" ? header.text : "";
			expect(headerText).toContain(`User request part ${i + 1} of ${parts.length}`);
			if (i < parts.length - 1) {
				expect(headerText).toContain('Reply only with "OK"');
			} else {
				expect(headerText).toContain("final part");
				expect(headerText).not.toContain('Reply only with "OK"');
			}
		}

		const reconstructedText = parts
			.flatMap(part => part.slice(1))
			.filter((block): block is Extract<ContentBlock, { type: "text" }> => block.type === "text")
			.map(block => block.text)
			.join("");
		expect(reconstructedText).not.toContain("\uFFFD");
		expect(reconstructedText).toBe(oversizedText);

		const images = parts
			.flatMap(part => part.slice(1))
			.filter((block): block is Extract<ContentBlock, { type: "image" }> => block.type === "image");
		expect(images).toEqual([{ type: "image", data: "IMG_C", mimeType: "image/png" }]);
	});

	it("throws a context-overflow error when replay or input exceeds maxBytes", () => {
		const messages: Message[] = [
			user("start"),
			assistantMessage([{ type: "text", text: "x".repeat(3_000) }], { api: "antigravity-acp", stopReason: "stop" }),
			user("next"),
		];
		expectContextOverflow(() => replayPrompts(messages, { chunkBytes: 1_600, maxBytes: 2_000 }));
		expect(replayPrompts(messages, { chunkBytes: 1_600, maxBytes: 10_000 }).length).toBeGreaterThan(1);

		const oversizedInput: ContentBlock[] = [{ type: "text", text: "y".repeat(3_000) }];
		expectContextOverflow(() => chunkInputBlocks(oversizedInput, { chunkBytes: 1_600, maxBytes: 2_000 }));
	});

	it("resumes the running turn when a mid-turn transcript ends in a tool result", () => {
		const prompts = replayPrompts(turn().slice(0, 3));
		expect(prompts).toHaveLength(1);
		const blocks = prompts[0]!;
		const last = blocks.at(-1);

		expect(blocks).toContainEqual({ type: "text", text: "check foo" });
		expect(blocks.at(-2)).toEqual({ type: "text", text: "## End of earlier conversation" });
		expect(last?.type === "text" && last.text).toContain("latest user request in the checkpoint");
	});

	it("sends trailing input after the history without a resume instruction", () => {
		const prompts = replayPrompts([...turn(), user("commit and push the changes")]);
		expect(prompts).toHaveLength(1);
		const blocks = prompts[0]!;

		expect(blocks.at(-2)).toEqual({ type: "text", text: "## End of earlier conversation" });
		expect(blocks.at(-1)).toEqual({ type: "text", text: "commit and push the changes" });
		expect(blocks.some(block => block.type === "text" && block.text.includes("latest user request"))).toBe(false);
	});

	it("elides oversized succeeded write_file content while keeping metadata and staying in one chunk", () => {
		const codeContent = "export const line = 'payload';\n".repeat(2_900); // ~89.9 KB
		const codeBytes = Buffer.byteLength(codeContent, "utf8");
		expect(codeBytes).toBeGreaterThan(85 * 1024);

		const agyCall = {
			name: "write_file",
			arguments: {
				TargetFile: "/repo/src/large.ts",
				CodeContent: codeContent,
				Overwrite: true,
				toolSummary: "Write large module",
			},
		};
		const prompts = replayPrompts(
			[
				user("create large.ts"),
				agyStep(
					{ type: "toolCall", id: "agy_write", name: "write", arguments: { path: "/repo/src/large.ts" } },
					agyCall,
				),
				toolResultMessage("agy_write", "Wrote file", { toolName: "write" }),
				assistantMessage([{ type: "text", text: "Created large.ts." }], {
					api: "antigravity-acp",
					stopReason: "stop",
				}),
				user("continue"),
			],
			{ chunkBytes: 8 * 1024 },
		);

		expect(prompts).toHaveLength(1);
		const blocks = prompts[0]!;
		const toolCallBlock = blocks.find(block => block.type === "text" && block.text.startsWith("<tool_call "));
		expect(toolCallBlock?.type).toBe("text");
		const serializedArgs =
			toolCallBlock?.type === "text"
				? /^<tool_call [^>]+>(.*)<\/tool_call>$/s.exec(toolCallBlock.text)?.[1]
				: undefined;
		expect(serializedArgs).toBeDefined();
		expect(Buffer.byteLength(serializedArgs!, "utf8")).toBeLessThanOrEqual(REPLAY_TOOL_CALL_ARGS_MAX_BYTES);

		expect(replayedTools(blocks)).toEqual([
			[
				"tool_call",
				"agy_write",
				"write_file",
				{
					TargetFile: "/repo/src/large.ts",
					CodeContent: `[omitted ${codeBytes} bytes; tool call already succeeded]`,
					Overwrite: true,
					toolSummary: "Write large module",
				},
			],
			["tool_result", "agy_write", "write_file", undefined],
		]);
	});

	it("elides oversized nested strings in succeeded edit_file arguments while keeping Path", () => {
		const bigTarget = `// old\n${"a".repeat(3_000)}`;
		const bigReplacement = `// new\n${"b".repeat(3_500)}`;
		const targetBytes = Buffer.byteLength(bigTarget, "utf8");
		const replacementBytes = Buffer.byteLength(bigReplacement, "utf8");

		const agyCall = {
			name: "edit_file",
			arguments: {
				Path: "/repo/src/module.ts",
				Edits: [
					{ Target: bigTarget, Replacement: bigReplacement },
					{ Target: "short old", Replacement: "short new" },
				],
			},
		};
		const prompts = replayPrompts([
			user("refactor module.ts"),
			agyStep(
				{ type: "toolCall", id: "agy_edit", name: "edit", arguments: { path: "/repo/src/module.ts" } },
				agyCall,
			),
			toolResultMessage("agy_edit", "Applied edits", { toolName: "edit" }),
			user("next"),
		]);

		expect(prompts).toHaveLength(1);
		expect(replayedTools(prompts[0]!)).toEqual([
			[
				"tool_call",
				"agy_edit",
				"edit_file",
				{
					Path: "/repo/src/module.ts",
					Edits: [
						{
							Target: `[omitted ${targetBytes} bytes; tool call already succeeded]`,
							Replacement: `[omitted ${replacementBytes} bytes; tool call already succeeded]`,
						},
						{ Target: "short old", Replacement: "short new" },
					],
				},
			],
			["tool_result", "agy_edit", "edit_file", undefined],
		]);
	});

	it("preserves full arguments verbatim for oversized failed and pending tool calls", () => {
		const failedContent = "f".repeat(6_000);
		const pendingContent = "p".repeat(6_000);

		const failedCall = {
			name: "write_file",
			arguments: { TargetFile: "/repo/fail.ts", CodeContent: failedContent },
		};
		const pendingCall = {
			name: "write_file",
			arguments: { TargetFile: "/repo/pending.ts", CodeContent: pendingContent },
		};

		const prompts = replayPrompts([
			user("write files"),
			agyStep({ type: "toolCall", id: "agy_fail", name: "write", arguments: { path: "/repo/fail.ts" } }, failedCall),
			toolResultMessage("agy_fail", "permission denied", { toolName: "write", isError: true }),
			agyStep(
				{ type: "toolCall", id: "agy_pending", name: "write", arguments: { path: "/repo/pending.ts" } },
				pendingCall,
			),
		]);

		expect(prompts).toHaveLength(1);
		expect(replayedTools(prompts[0]!)).toEqual([
			["tool_call", "agy_fail", "write_file", failedCall.arguments],
			["tool_result", "agy_fail", "write_file", undefined],
			["tool_call", "agy_pending", "write_file", pendingCall.arguments],
		]);
	});

	it("preserves full arguments verbatim for succeeded tool calls within REPLAY_TOOL_CALL_ARGS_MAX_BYTES", () => {
		const mediumContent = "m".repeat(REPLAY_TOOL_CALL_FIELD_MAX_BYTES + 1_000);
		const agyCall = {
			name: "write_file",
			arguments: { TargetFile: "/repo/small.ts", CodeContent: mediumContent },
		};
		expect(Buffer.byteLength(JSON.stringify(agyCall.arguments), "utf8")).toBeLessThanOrEqual(
			REPLAY_TOOL_CALL_ARGS_MAX_BYTES,
		);

		const prompts = replayPrompts([
			user("write small.ts"),
			agyStep({ type: "toolCall", id: "agy_small", name: "write", arguments: { path: "/repo/small.ts" } }, agyCall),
			toolResultMessage("agy_small", "ok", { toolName: "write" }),
			user("done"),
		]);

		expect(prompts).toHaveLength(1);
		expect(replayedTools(prompts[0]!)).toEqual([
			["tool_call", "agy_small", "write_file", agyCall.arguments],
			["tool_result", "agy_small", "write_file", undefined],
		]);
	});

	it("bounds succeeded tool calls with many small array items or scalars to REPLAY_TOOL_CALL_ARGS_MAX_BYTES", () => {
		const manyItemsCall = {
			name: "batch_tool",
			arguments: {
				Path: "/repo/index.ts",
				StartLine: 1,
				Overwrite: false,
				Items: Array.from({ length: 300 }, (_, i) => `item-${String(i).padStart(3, "0")}-short-entry`),
			},
		};
		const manyScalarsArgs: Record<string, unknown> = {};
		for (let i = 0; i < 200; i++) {
			manyScalarsArgs[`field_${String(i).padStart(3, "0")}`] = "s".repeat(30);
		}
		const manyScalarsCall = { name: "wide_tool", arguments: manyScalarsArgs };

		const prompts = replayPrompts([
			user("run batch"),
			agyStep({ type: "toolCall", id: "agy_items", name: "batch_tool", arguments: {} }, manyItemsCall),
			toolResultMessage("agy_items", "ok", { toolName: "batch_tool" }),
			agyStep({ type: "toolCall", id: "agy_scalars", name: "wide_tool", arguments: {} }, manyScalarsCall),
			toolResultMessage("agy_scalars", "ok", { toolName: "wide_tool" }),
			user("continue"),
		]);

		expect(prompts).toHaveLength(1);
		const blocks = prompts[0]!;
		const toolCallBlocks = blocks.filter(
			(block): block is Extract<ContentBlock, { type: "text" }> =>
				block.type === "text" && block.text.startsWith("<tool_call "),
		);
		expect(toolCallBlocks).toHaveLength(2);
		for (const block of toolCallBlocks) {
			const argsJson = /^<tool_call [^>]+>(.*)<\/tool_call>$/s.exec(block.text)?.[1];
			expect(argsJson).toBeDefined();
			expect(Buffer.byteLength(argsJson!, "utf8")).toBeLessThanOrEqual(REPLAY_TOOL_CALL_ARGS_MAX_BYTES);
		}

		const tools = replayedTools(blocks);
		const itemsReplayed = tools.find(entry => entry[0] === "tool_call" && entry[1] === "agy_items")?.[3] as Record<
			string,
			unknown
		>;
		expect(itemsReplayed).toMatchObject({
			Path: "/repo/index.ts",
			StartLine: 1,
			Overwrite: false,
			_note: "tool call already succeeded",
		});
		expect(typeof itemsReplayed._omittedBytes).toBe("number");
		expect(itemsReplayed._omittedBytes as number).toBeGreaterThan(REPLAY_TOOL_CALL_ARGS_MAX_BYTES);
		expect("Items" in itemsReplayed).toBe(false);

		const scalarsReplayed = tools.find(
			entry => entry[0] === "tool_call" && entry[1] === "agy_scalars",
		)?.[3] as Record<string, unknown>;
		expect(Object.keys(scalarsReplayed).sort()).toEqual(["_note", "_omittedBytes"]);
		expect(scalarsReplayed._note).toBe("tool call already succeeded");
		expect(scalarsReplayed._omittedBytes as number).toBeGreaterThan(REPLAY_TOOL_CALL_ARGS_MAX_BYTES);
	});
});

describe("antigravity-cli toolResultDelivery", () => {
	it("keeps small text inline over MCP and sends nothing ahead of it", () => {
		expect(toolResultDelivery(toolResultMessage("agy_1", "x".repeat(8 * 1024)), "read_file")).toEqual({
			mcp: { content: [{ type: "text", text: "x".repeat(8 * 1024) }], isError: false },
			prompt: [],
		});
	});

	it("moves text over agy's MCP inline limit, measured in UTF-8 bytes, into a tool_result prompt block", () => {
		// 3,000 CJK chars = 9,000 UTF-8 bytes: under the limit in UTF-16 units, over it in bytes.
		const text = "表".repeat(3000);
		const image = img("c21hbGw=");
		const delivery = toolResultDelivery(
			toolResultMessage("agy_1", "", { content: [{ type: "text", text }, image], isError: true }),
			"read_file",
		);

		expect(delivery.mcp).toEqual({
			content: [{ type: "text", text: "[The full output of this result is attached to the next message.]" }],
			isError: true,
		});
		// agy sees the tool under the name it called, not the omp tool it ran as.
		expect(delivery.prompt).toEqual([
			{ type: "text", text: 'Full output returned by `read_file` (failed):\n<tool_result name="read_file">' },
			{ type: "text", text },
			image,
			{ type: "text", text: "</tool_result>" },
		]);
	});

	it("keeps small text inline but moves images into the prompt block", () => {
		const image = img("c21hbGw=");
		const delivery = toolResultDelivery(
			toolResultMessage("agy_1", "", { content: [{ type: "text", text: "Read image" }, image] }),
			"read_file",
		);

		expect(delivery.mcp.content).toEqual([
			{ type: "text", text: "Read image" },
			{ type: "text", text: "[The images from this result are attached to the next message.]" },
		]);
		expect(delivery.prompt.slice(1)).toEqual([image, { type: "text", text: "</tool_result>" }]);
	});
});
