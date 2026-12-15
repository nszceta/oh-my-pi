import { expect, it } from "bun:test";
import * as AIError from "@oh-my-pi/pi-ai/error";

it("does not retry a context overflow because the diagnostic filename contains 503", () => {
	const detail =
		'Summarization failed: 400 {"type":"error","error":{"type":"invalid_request_error",' +
		'"message":"prompt is too long: 3030000 tokens > 1000000 maximum"}}\n' +
		"raw-http-request=/home/u/.omp/logs/http-400-requests/1787022540720-3o503gxo48bvb.json";
	const id = AIError.classify(new Error(detail), "anthropic-messages");
	expect(AIError.is(id, AIError.Flag.ContextOverflow)).toBe(true);
	expect(AIError.is(id, AIError.Flag.Transient)).toBe(false);
});

it.each([
	["503 Service Unavailable", true],
	["HTTP 429 from provider", true],
	["auth-gateway 524: <none>", true],
	["auth-gateway 404: not found", false],
	["model gpt-500x rejected the request", false],
] as const)("classifies %j as transient=%s", (text, transient) => {
	const id = AIError.classify(new Error(text), "anthropic-messages");
	expect(AIError.is(id, AIError.Flag.Transient)).toBe(transient);
});

it("classifies Antigravity CLI upstream NOT_FOUND 404 as transient while keeping other 404s and non-matching agy 4xx terminal", () => {
	const agy404 = new Error("Antigravity CLI request failed: NOT_FOUND (code 404): Requested entity was not found.");
	const agyId = AIError.classify(agy404, "antigravity-acp");
	expect(AIError.is(agyId, AIError.Flag.Transient)).toBe(true);
	expect(AIError.retriable(agyId)).toBe(true);
	expect(AIError.isProviderRetryableError(agy404)).toBe(true);

	// Scoped to antigravity-acp: another API with the same text stays terminal.
	const wrongApiId = AIError.classify(agy404, "anthropic-messages");
	expect(AIError.is(wrongApiId, AIError.Flag.Transient)).toBe(false);

	// Bare Google 404 without the Antigravity CLI envelope stays terminal.
	const bare404 = new Error("NOT_FOUND (code 404): Requested entity was not found.");
	const bareId = AIError.classify(bare404, "google-generative-ai");
	expect(AIError.is(bareId, AIError.Flag.Transient)).toBe(false);
	expect(AIError.isProviderRetryableError(bare404)).toBe(false);

	// Other Antigravity CLI 4xx errors stay terminal.
	const agy400 = new Error("Antigravity CLI request failed: INVALID_ARGUMENT (code 400): bad request");
	const agy400Id = AIError.classify(agy400, "antigravity-acp");
	expect(AIError.is(agy400Id, AIError.Flag.Transient)).toBe(false);
	expect(AIError.isProviderRetryableError(agy400)).toBe(false);
});
