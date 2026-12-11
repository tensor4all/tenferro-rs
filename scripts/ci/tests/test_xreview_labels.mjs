// The `verdict at head` status must be written for an approval that carries no literal `VERDICT:` token,
// even when the PR has no xreview label (#3071). `issue_comment` runs use the default branch's copy of the
// workflow, so this PR cannot exercise itself; these tests run the *real* decision logic instead.
//
// The logic lives inline in `.github/workflows/xreview-labels.yml` (github-script cannot import a repo module
// without adding another file to the workflow job), so the script is extracted from the workflow and executed
// against fake payloads -- no copy of it is kept here.
//
//   node --test scripts/ci/tests/test_xreview_labels.mjs

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
const WORKFLOW = join(ROOT, ".github", "workflows", "xreview-labels.yml");

// The 40-hex head reviewers name in prose; `aboutHead` matches its first 12 characters.
const HEAD = "8427ffed081" + "0123456789abcdef0123456789abcdef".slice(0, 29);
assert.match(HEAD, /^[0-9a-f]{40}$/);

function inlineScript() {
  const lines = readFileSync(WORKFLOW, "utf8").split("\n");
  const start = lines.findIndex((line) => /^\s+script:\s*\|\s*$/.test(line));
  assert.notEqual(start, -1, `${WORKFLOW} must inline the github-script body`);
  const indent = lines[start].match(/^\s*/)[0].length + 2;
  const body = [];
  for (const line of lines.slice(start + 1)) {
    if (line.trim() === "") {
      body.push("");
      continue;
    }
    if (line.match(/^\s*/)[0].length < indent) break;
    body.push(line.slice(indent));
  }
  assert.match(body.join("\n"), /createCommitStatus/, `${WORKFLOW} must publish the commit status inline`);
  return body.join("\n");
}

const SCRIPT = inlineScript();

/** Run the workflow's real script with a fake API and collect what it wrote. */
async function run(payload, { labels = [], comments, reviews = [], head = HEAD } = {}) {
  // The script does not trust the event's comment: it lists every comment on the issue, which includes the
  // one that triggered the run. Default to exactly that.
  if (comments === undefined) comments = payload.comment ? [payload.comment] : [];
  const statuses = [];
  const labelCalls = [];
  const github = {
    paginate: async (fn, params) => (await fn(params)).data,
    rest: {
      pulls: {
        get: async () => ({ data: { number: 3071, head: { sha: head } } }),
        listReviews: async () => ({ data: reviews }),
      },
      issues: {
        listLabelsOnIssue: async () => ({ data: labels.map((name) => ({ name })) }),
        listComments: async () => ({ data: comments }),
        removeLabel: async ({ name }) => {
          labelCalls.push(`remove:${name}`);
        },
        addLabels: async ({ labels: added }) => {
          labelCalls.push(`add:${added.join(",")}`);
        },
      },
      repos: {
        createCommitStatus: async (params) => {
          statuses.push(params);
        },
      },
    },
  };
  const context = {
    repo: { owner: "tensor4all", repo: "tenferro-rs" },
    payload,
    eventName: payload.comment ? "issue_comment" : "pull_request",
  };
  const logs = [];
  const scope = new Function("github", "context", "console", `return (async () => {\n${SCRIPT}\n})();`);
  await scope(github, context, { log: (...args) => logs.push(args.join(" ")) });
  return { statuses, labelCalls, logs };
}

/** An `issue_comment` payload: a plain comment on a PR, exactly what #3071 got. */
function commentEvent(body) {
  return {
    action: "created",
    issue: { number: 3071, pull_request: { url: "https://api.github.com/repos/tensor4all/tenferro-rs/pulls/3071" } },
    comment: { body },
  };
}

test("(a) prose approval, no VERDICT token, no xreview label: one success status at head", async () => {
  // The measured body from #3071: hexes.length > 0, so it is about this head only.
  const { statuses } = await run(commentEvent(`Approved at head ${HEAD.slice(0, 11)}.`), { labels: [] });
  assert.equal(statuses.length, 1, "exactly one createCommitStatus call");
  assert.equal(statuses[0].state, "success");
  assert.equal(statuses[0].sha, HEAD);
  assert.equal(statuses[0].context, "verdict at head");
  assert.equal(statuses[0].description, "approved at this head");
});

test("(b) literal `Verdict: APPROVE <sha>` with a label present: still one success status", async () => {
  const { statuses, labelCalls } = await run(commentEvent(`Verdict: APPROVE ${HEAD}`), {
    labels: ["xreview:requested"],
  });
  assert.equal(statuses.length, 1, "exactly one createCommitStatus call");
  assert.equal(statuses[0].state, "success");
  assert.equal(statuses[0].sha, HEAD);
  // `manages` still gates the labels only.
  assert.deepEqual(labelCalls, ["remove:xreview:requested", "add:xreview:done"]);
});

test("(c) a comment that is no verdict: no status write", async () => {
  const { statuses } = await run(commentEvent("thanks"), { labels: [] });
  assert.deepEqual(statuses, [], "no createCommitStatus call for a plain comment");
});

test("(d) changes requested keeps today's failure behaviour", async () => {
  const { statuses } = await run(commentEvent("VERDICT: CHANGES_REQUESTED"), { labels: [] });
  assert.equal(statuses.length, 1);
  assert.equal(statuses[0].state, "failure");
  assert.equal(statuses[0].sha, HEAD);
});

test("prose approval that names an older head writes nothing", async () => {
  const { statuses } = await run(commentEvent("Approved at head deadbeefdead."), { labels: [] });
  assert.deepEqual(statuses, [], "an approval of another head must not mark this head approved");
});

// A negated or compound "approved" is not an approval: none of these may write a success status at the
// head, and none is a verdict, so a comment writes no status at all.
for (const body of [
  "not approved — see the notes",
  "not yet approved",
  "isn't approved",
  "never approved",
  `not approved at head ${HEAD}`, // names this head, yet says it is not approved
  "cannot be approved until CI passes",
  `No one has approved at head ${HEAD}`, // names this head, yet nobody approved it
  "None of this is approved",
  "Nothing has been approved",
  "approved-by the reviewer",
  "pre-approved",
  "auto-approved",
]) {
  test(`no status for a non-approval: ${JSON.stringify(body)}`, async () => {
    const { statuses } = await run(commentEvent(body), { labels: [] });
    assert.deepEqual(statuses, [], `\`${body}\` must not write a commit status`);
  });
}

test("no status for a non-approval: a non-ASCII hyphen makes a compound too", async () => {
  // U+2010 HYPHEN and U+2011 NON-BREAKING HYPHEN join a compound; U+2013/U+2014 are punctuation dashes.
  for (const body of [`pre\u2010approved at head ${HEAD}`, `approved\u2011by the reviewer at head ${HEAD}`]) {
    const { statuses } = await run(commentEvent(body), { labels: [] });
    assert.deepEqual(statuses, [], `\`${body}\` must not write a commit status`);
  }
});

test("a real approval still wins next to a negated one", async () => {
  const { statuses } = await run(commentEvent(`Approved at head ${HEAD.slice(0, 11)}. Not approved by CI.`), {
    labels: [],
  });
  assert.equal(statuses.length, 1, "exactly one createCommitStatus call");
  assert.equal(statuses[0].state, "success");
  assert.equal(statuses[0].sha, HEAD);
});

// The negation window ends at the clause boundary (including `,`, U+2013 and U+2014), so a negation in an
// earlier clause does not veto the approval that follows it. Each must write exactly one success status.
for (const [what, body] of [
  ["Not a blocker. Approved at head", `Not a blocker. Approved at head ${HEAD.slice(0, 11)}.`],
  ["Without objections: Approved at head", `Without objections: Approved at head ${HEAD.slice(0, 11)}.`],
  ["No blockers, approved at head", `No blockers, approved at head ${HEAD}.`],
  ["Not a blocker — approved at head", `Not a blocker \u2014 approved at head ${HEAD}.`],
  ["Not a blocker – approved at head", `Not a blocker \u2013 approved at head ${HEAD}.`],
  ["cannot find a problem, approved at head", `cannot find a problem, approved at head ${HEAD}`],
]) {
  test(`a negation in an earlier clause does not veto the approval: ${JSON.stringify(what)}`, async () => {
    const { statuses } = await run(commentEvent(body), { labels: [] });
    assert.equal(statuses.length, 1, "exactly one createCommitStatus call");
    assert.equal(statuses[0].state, "success");
    assert.equal(statuses[0].sha, HEAD);
    assert.equal(statuses[0].description, "approved at this head");
  });
}

// En/em dashes (U+2013/U+2014) are punctuation, not hyphen joiners, so an approval glued to one still approves.
for (const [what, body] of [
  ["LGTM—approved at head", `LGTM\u2014approved at head ${HEAD}.`],
  ["LGTM–approved at head", `LGTM\u2013approved at head ${HEAD}.`],
  ["Approved—notes are minor", "Approved\u2014notes are minor."],
]) {
  test(`an en/em dash next to approved is punctuation, not a compound: ${JSON.stringify(what)}`, async () => {
    const { statuses } = await run(commentEvent(body), { labels: [] });
    assert.equal(statuses.length, 1, "exactly one createCommitStatus call");
    assert.equal(statuses[0].state, "success");
    assert.equal(statuses[0].sha, HEAD);
    assert.equal(statuses[0].description, "approved at this head");
  });
}

test("a label alone does not mark the head approved (push still reports failure)", async () => {
  const { statuses } = await run(
    { action: "synchronize", pull_request: { number: 3071 } },
    { labels: ["xreview:requested"] },
  );
  assert.equal(statuses.length, 1, "a push reports the head");
  assert.equal(statuses[0].state, "failure");
});
