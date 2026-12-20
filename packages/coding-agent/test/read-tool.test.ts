import { afterEach, beforeEach, describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import * as path from "node:path";
import type { ImageContent } from "@oh-my-pi/pi-ai";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import type { ToolSession } from "@oh-my-pi/pi-coding-agent/tools";
import { wrapToolWithMetaNotice } from "@oh-my-pi/pi-coding-agent/tools/output-meta";
import { ReadTool } from "@oh-my-pi/pi-coding-agent/tools/read";
import { TempDir } from "@oh-my-pi/pi-utils";
import { textOutput } from "./helpers/Ucodingagen26";

const TINY_PNG_BASE64 =
	"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==";

function createArtifactReadSession(
	cwd: string,
	settingsOverrides: Record<string, unknown> = {},
): { session: ToolSession; artifactCount: () => number } {
	const artifactsDir = path.join(cwd, ".artifacts");
	let nextId = 0;
	const session: ToolSession = {
		cwd,
		hasUI: false,
		getSessionFile: () => path.join(cwd, "session.jsonl"),
		getSessionSpawns: () => "*",
		getArtifactsDir: () => artifactsDir,
		localProtocolOptions: { getArtifactsDir: () => artifactsDir },
		allocateOutputArtifact: async () => {
			const id = String(nextId++);
			const artifactPath = path.join(artifactsDir, "local", `${id}.log`);
			await fs.mkdir(path.dirname(artifactPath), { recursive: true });
			return { id, path: artifactPath };
		},
		settings: Settings.isolated({
			"edit.mode": "hashline",
			"read.summarize.enabled": false,
			...settingsOverrides,
		}),
	};
	return { session, artifactCount: () => nextId };
}

function parseNumberedRows(text: string): Map<number, string> {
	const rows = new Map<number, string>();
	for (const line of text.split("\n")) {
		const match = /^(\d+):(.*)$/.exec(line);
		if (match) rows.set(Number(match[1]), match[2]!);
	}
	return rows;
}

function extractNextTarget(text: string): string | undefined {
	return /; next: read ([^;\]]+)/.exec(text)?.[1];
}

function stripPaginationFooter(text: string): string {
	return text.replace(/\n\n\[Showing lines [^\]]+\]$/, "");
}

it("resolves registered image attachments and lists their URIs for unknown ids", async () => {
	using dir = TempDir.createSync("read-attachment-");
	const sourcePath = dir.join("original.png");
	await Bun.write(sourcePath, Buffer.from(TINY_PNG_BASE64, "base64"));
	const image: ImageContent = { type: "image", data: TINY_PNG_BASE64, mimeType: "image/png" };
	const session: ToolSession = {
		cwd: dir.path(),
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => "*",
		settings: Settings.isolated({ "images.noAutoResize": true }),
		getImageAttachments: () => [{ label: "Image #1", uri: "attachment://1", image, sourcePath }],
	};
	const tool = new ReadTool(session);
	const attachment = await tool.execute("attachment", { path: "attachment://1" });
	const file = await tool.execute("file", { path: sourcePath });
	expect(attachment.content).toEqual(file.content);
	expect(attachment.content).toContainEqual(image);
	await expect(tool.execute("missing", { path: "attachment://2" })).rejects.toThrow(
		"Could not resolve image attachment 'attachment://2'. Available attachment URIs: attachment://1.",
	);
});

describe("read tool explicit range pagination", () => {
	let dir: TempDir;

	beforeEach(() => {
		dir = TempDir.createSync("read-explicit-pagination-");
	});

	afterEach(() => {
		dir.removeSync();
	});

	it("paginates an oversized explicit range, emits next-range hint, and saves complete range to local:// artifact", async () => {
		const lines = Array.from({ length: 480 }, (_, i) => `row-${String(i + 1).padStart(3, "0")}`);
		await Bun.write(dir.join("big.txt"), `${lines.join("\n")}\n`);
		const { session } = createArtifactReadSession(dir.path());
		const tool = wrapToolWithMetaNotice(new ReadTool(session));

		const result = await tool.execute("page-1", { path: "big.txt:1-480" });
		const text = textOutput(result);

		expect(text).toContain("1:row-001");
		expect(text).toContain("120:row-120");
		expect(text).not.toContain("121:row-121");
		expect(text).not.toContain("480:row-480");
		expect(text).toContain("Showing lines 1-120 of 480");
		expect(text).toContain("next: read big.txt:121-480");
		// Wrapped execution must not duplicate the inlined pagination notice.
		expect(text.match(/\[Showing lines /g)?.length).toBe(1);

		const artifactMatch = /Read (local:\/\/\d+\.log) for full output/.exec(text);
		expect(artifactMatch).not.toBeNull();
		const artifactUrl = artifactMatch![1]!;
		const fullSaved = textOutput(await tool.execute("artifact", { path: `${artifactUrl}:raw:1-500` }));
		expect(fullSaved).toContain("1:row-001");
		expect(fullSaved).toContain("480:row-480");
	});

	it("paginates by the 6 KiB byte budget before 120 lines and recovers full output via artifact", async () => {
		const lines = Array.from({ length: 80 }, (_, i) => `row-${String(i + 1).padStart(2, "0")}-${"x".repeat(190)}`);
		await Bun.write(dir.join("wide.txt"), `${lines.join("\n")}\n`);
		const { session } = createArtifactReadSession(dir.path());
		const tool = wrapToolWithMetaNotice(new ReadTool(session));

		const result = await tool.execute("byte-page-1", { path: "wide.txt:1-80" });
		const text = textOutput(result);
		const shown = parseNumberedRows(text);
		expect(shown.size).toBeGreaterThan(0);
		expect(shown.size).toBeLessThan(80);
		expect(text).toContain(`Showing lines 1-${shown.size} of 80 (6.0KB limit)`);
		expect(text).toContain(`next: read wide.txt:${shown.size + 1}-80`);

		const artifactUrl = /Read (local:\/\/\d+\.log) for full output/.exec(text)?.[1];
		expect(artifactUrl).toBeDefined();
		const fullSaved = textOutput(await tool.execute("artifact", { path: `${artifactUrl}:raw:1-100` }));
		expect(fullSaved).toContain("1:row-01-");
		expect(fullSaved).toContain("80:row-80-");
	});

	it("follows next-range hints across raw pages with zero gaps and zero duplicates", async () => {
		const lines = Array.from({ length: 300 }, (_, i) => `raw-line-${String(i + 1).padStart(3, "0")}`);
		await Bun.write(dir.join("raw.txt"), `${lines.join("\n")}\n`);
		const { session } = createArtifactReadSession(dir.path());
		const tool = wrapToolWithMetaNotice(new ReadTool(session));

		const collectedParts: string[] = [];
		let pages = 0;
		let target: string | undefined = "raw.txt:raw:1-300";
		while (target) {
			pages++;
			const text = textOutput(await tool.execute(`raw-${pages}`, { path: target }));
			collectedParts.push(stripPaginationFooter(text));
			target = extractNextTarget(text);
		}
		expect(pages).toBe(3);
		expect(collectedParts.join("")).toBe(`${lines.join("\n")}\n`);
	});

	it("keeps non-raw leading and trailing context semantics clean across paginated boundaries", async () => {
		const lines = Array.from({ length: 350 }, (_, i) => `item-${String(i + 1).padStart(3, "0")}`);
		await Bun.write(dir.join("ctx.txt"), `${lines.join("\n")}\n`);
		const { session } = createArtifactReadSession(dir.path());
		const tool = wrapToolWithMetaNotice(new ReadTool(session));

		// Page 1: 10-280 -> leading context line 9, requested 10..129, NO trailing context 130..132.
		const p1Text = textOutput(await tool.execute("ctx-1", { path: "ctx.txt:10-280" }));
		const p1Rows = parseNumberedRows(p1Text);
		expect(p1Rows.get(9)).toBe("item-009");
		expect(p1Rows.get(10)).toBe("item-010");
		expect(p1Rows.get(129)).toBe("item-129");
		expect(p1Rows.has(130)).toBe(false);
		expect(p1Text).toContain("Showing lines 10-129 of 271 selected (10-280)");
		const next1 = extractNextTarget(p1Text);
		expect(next1).toBe("ctx.txt:130-280");

		// Page 2: 130-280 -> leading context line 129, requested 130..249, NO trailing context 250..252.
		const p2Text = textOutput(await tool.execute("ctx-2", { path: next1! }));
		const p2Rows = parseNumberedRows(p2Text);
		expect(p2Rows.get(129)).toBe("item-129");
		expect(p2Rows.get(130)).toBe("item-130");
		expect(p2Rows.get(249)).toBe("item-249");
		expect(p2Rows.has(250)).toBe(false);
		const next2 = extractNextTarget(p2Text);
		expect(next2).toBe("ctx.txt:250-280");

		// Page 3 (final page): 250-280 fits -> leading context 249, requested 250..280, trailing context 281..283.
		const p3Text = textOutput(await tool.execute("ctx-3", { path: next2! }));
		const p3Rows = parseNumberedRows(p3Text);
		expect(p3Rows.get(249)).toBe("item-249");
		expect(p3Rows.get(250)).toBe("item-250");
		expect(p3Rows.get(280)).toBe("item-280");
		expect(p3Rows.get(281)).toBe("item-281");
		expect(p3Rows.get(283)).toBe("item-283");
		expect(extractNextTarget(p3Text)).toBeUndefined();

		// Requested-range partitions cover 10..280 with zero gaps and zero duplicates.
		const requestedSeen: number[] = [];
		for (const [rows, start, end] of [
			[p1Rows, 10, 129],
			[p2Rows, 130, 249],
			[p3Rows, 250, 280],
		] as const) {
			for (let line = start; line <= end; line++) {
				expect(rows.get(line)).toBe(`item-${String(line).padStart(3, "0")}`);
				requestedSeen.push(line);
			}
		}
		expect(requestedSeen).toEqual(Array.from({ length: 271 }, (_, i) => i + 10));
	});

	it("makes forward progress when the leading context or first line exceeds the 6 KiB soft budget", async () => {
		const lines = ["C".repeat(10_000), "A".repeat(10_000), "B".repeat(10_000), "D".repeat(100)];
		await Bun.write(dir.join("fat.txt"), `${lines.join("\n")}\n`);
		const { session } = createArtifactReadSession(dir.path(), { "tools.outputMaxColumns": 0 });
		const tool = wrapToolWithMetaNotice(new ReadTool(session));

		// Raw multi-line range with 10 KiB lines: emits 1 line per page, concatenates cleanly.
		const parts: string[] = [];
		let target: string | undefined = "fat.txt:raw:2-4";
		while (target) {
			const text = textOutput(await tool.execute("fat-raw", { path: target }));
			parts.push(stripPaginationFooter(text));
			target = extractNextTarget(text);
		}
		expect(parts.join("")).toBe(`${lines.slice(1).join("\n")}\n`);

		// Non-raw range whose leading context (line 1) exceeds 6 KiB drops leading context and advances cleanly.
		const nonRaw = textOutput(await tool.execute("fat-nonraw", { path: "fat.txt:2-4" }));
		expect(nonRaw).toContain("2:AAAA");
		expect(nonRaw).not.toContain("1:CCCC");
		expect(extractNextTarget(nonRaw)).toBe("fat.txt:3-4");
	});

	it("leaves small explicit ranges, raw ranges under budget, and bare whole-file defaultLimit unchanged", async () => {
		const lines = Array.from({ length: 350 }, (_, i) => `row-${String(i + 1).padStart(3, "0")}`);
		await Bun.write(dir.join("normal.txt"), `${lines.join("\n")}\n`);
		const { session, artifactCount } = createArtifactReadSession(dir.path());
		const tool = wrapToolWithMetaNotice(new ReadTool(session));

		// Exact 120-line range under 6 KiB does not paginate and keeps trailing context.
		const exact = textOutput(await tool.execute("exact-120", { path: "normal.txt:1-120" }));
		const exactRows = parseNumberedRows(exact);
		expect(exactRows.get(1)).toBe("row-001");
		expect(exactRows.get(120)).toBe("row-120");
		expect(exactRows.get(123)).toBe("row-123");
		expect(exact).not.toContain("next: read");
		expect(artifactCount()).toBe(0);

		// Raw range under budget stays verbatim and exact.
		const smallRaw = textOutput(await tool.execute("small-raw", { path: "normal.txt:raw:10-25" }));
		expect(smallRaw).toBe(`${lines.slice(9, 25).join("\n")}\n`);
		expect(artifactCount()).toBe(0);

		// Bare whole-file read still respects read.defaultLimit (300 lines), unaffected by explicit-range cap.
		const bare = textOutput(await tool.execute("bare", { path: "normal.txt" }));
		const bareRows = parseNumberedRows(bare);
		expect(bareRows.size).toBe(300);
		expect(bareRows.get(300)).toBe("row-300");
		expect(bare).not.toContain("next: read");
		expect(artifactCount()).toBe(0);
	});
});
