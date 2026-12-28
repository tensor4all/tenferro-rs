// Comment verdicts must name the exact current head outside quoted/code examples, following
// tensor4all/.github#10 (1bf242c5), scripts/test_xreview_labels.js. Native reviews bind via commit_id.
// Keep tenferro's standalone commit-status transport: issue_comment runs use the default branch's
// workflow, so these tests execute the real inline decision logic with fake API responses.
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

// Comment verdicts must name this entire 40-hex head.
const HEAD = "8427ffed081" + "0123456789abcdef0123456789abcdef".slice(0, 29);
assert.match(HEAD, /^[0-9a-f]{40}$/);
// The commit an `issue_comment` run executes at: the default branch tip, i.e. `github.sha`/`context.sha`.
// The status must never be created against it (#3089).
const MAIN = "d7effccfe4dcf6f988c11bdd698e57f91aeb00e3";
// The PR's base-branch SHA, a different main commit. Also never a status target.
const BASE = "0123456789abcdef0123456789abcdef01234567";
assert.match(MAIN, /^[0-9a-f]{40}$/);
assert.match(BASE, /^[0-9a-f]{40}$/);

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

const WRITER = { id: 1, login: "writer", type: "User" };
const byWriter = (item) => ({ user: WRITER, ...item });

/** Run the workflow's real script with a fake API and collect what it wrote. */
async function run(payload, { labels = [], comments, reviews = [], head = HEAD, base = BASE, eventSha = MAIN, permission = async () => "write", fail = [], calls = [] } = {}) {
  // `fail` names label calls that throw a server error; `calls` records the order of all writes.
  const labelApi = (call) => {
    calls.push(call);
    if (fail.includes(call)) throw Object.assign(new Error(`${call} failed`), { status: 500 });
  };
  // The script does not trust the event's comment: it lists every comment on the issue, which includes the
  // one that triggered the run. Default to exactly that.
  if (comments === undefined) comments = payload.comment ? [payload.comment] : [];
  const statuses = [];
  const labelCalls = [];
  // The number the script passes to `pulls.get`: it must be the payload's PR number, not another field.
  const pullNumbers = [];
  const github = {
    paginate: async (fn, params) => (await fn(params)).data,
    rest: {
      pulls: {
        get: async ({ pull_number }) => {
          pullNumbers.push(pull_number);
          return { data: { number: pull_number, state: "open", head: { sha: head }, base: { sha: base } } };
        },
        listReviews: async () => ({ data: reviews.map(byWriter) }),
      },
      issues: {
        listLabelsOnIssue: async () => {
          if (fail.includes("list")) throw Object.assign(new Error("list failed"), { status: 500 });
          return { data: labels.map((name) => ({ name })) };
        },
        listComments: async () => ({ data: comments.map(byWriter) }),
        removeLabel: async ({ name }) => {
          labelApi(`remove:${name}`);
          labelCalls.push(`remove:${name}`);
        },
        addLabels: async ({ labels: added }) => {
          labelApi(`add:${added.join(",")}`);
          labelCalls.push(`add:${added.join(",")}`);
        },
      },
      repos: {
        getCollaboratorPermissionLevel: async ({ username }) => ({
          data: { permission: await permission(username), user: { id: WRITER.id } },
        }),
        createCommitStatus: async (params) => {
          calls.push(`status:${params.state}`);
          statuses.push(params);
        },
      },
    },
  };
  const context = {
    repo: { owner: "tensor4all", repo: "tenferro-rs" },
    payload,
    eventName: payload.comment ? "issue_comment" : payload.review ? "pull_request_review" : "pull_request",
    // github-script exposes the run's own commit as `context.sha`: the default branch tip on
    // `issue_comment`, the merge ref on `pull_request`.
    sha: eventSha,
  };
  const logs = [];
  const scope = new Function("github", "context", "console", `return (async () => {\n${SCRIPT}\n})();`);
  await scope(github, context, { log: (...args) => logs.push(args.join(" ")) });
  return { statuses, labelCalls, logs, pullNumbers };
}

/** An `issue_comment` payload: a plain comment on a PR, exactly what #3071 got. */
function commentEvent(body) {
  return {
    action: "created",
    issue: { number: 3071, pull_request: { url: "https://api.github.com/repos/tensor4all/tenferro-rs/pulls/3071" } },
    comment: { body },
  };
}

test("merged #10 comment-verdict fixtures", async (t) => {
  const other = HEAD.slice(0, -1) + (HEAD.endsWith("0") ? "1" : "0");
  const verdict = `Verdict: APPROVE ${HEAD}`;
  for (const [name, body, state = null] of [
    ["exact current head", verdict, "success"],
    ["old head sharing the first 39 hexes", `Verdict: APPROVE ${other}`],
    ["missing SHA", "Verdict: APPROVE"],
    ["abbreviated SHA", `Verdict: APPROVE ${HEAD.slice(0, 12)}`],
    ["SHA on unrelated line", `Verdict: APPROVE\nHead: ${HEAD}`],
    ["stale verdict with current head in prose", `Context: ${HEAD}\nVerdict: APPROVE ${other}`],
    ["ambiguous multi-SHA line", `Verdict: APPROVE ${other} (not ${HEAD})`],
    ["backtick fence", `\`\`\`js\n${verdict}\n\`\`\``],
    ["tilde fence", `~~~text\n${verdict}\n~~~`],
    ["indented fence", `   \`\`\`\n${verdict}`],
    ["block quote", `> ${verdict}`],
    ["lazy block quote", `> Example:\n${verdict}`],
    ["quote reply fence", `> \`\`\`\n> ${verdict}\n> \`\`\``],
    ["quote followed by fence", `> Example:\n\`\`\`\nexample\n\n${verdict}\n\`\`\``],
    ["inline code", `\`${verdict}\``],
    ["multiline inline code", `\`example\n${verdict}\n\``],
    ["escaped tick before prose code span", `\\\` example \`\nApproved at head ${HEAD}.\n\``],
    ["escaped tick before literal code span", `\\\` example \`\n${verdict}\n\``],
    ["even backslashes before code opener", `\\\\\`\nApproved at head ${HEAD}.\n\``],
    ["escaped first tick leaves a code opener", `\\\`\`\nApproved at head ${HEAD}.\n\``],
    ["escaped first tick leaves a literal code opener", `\\\`\`\n${verdict}\n\``],
    ["escaped first tick leaves a double-code opener", `\\\`\`\`\nApproved at head ${HEAD}.\n\`\``],
    ["Unicode line separator is not a prose line", `Example:\u2028Approved at head ${HEAD}.`],
    ["Unicode paragraph separator is not a prose line", `Example:\u2029Approved at head ${HEAD}.`],
    ["Unicode line separator is not a literal verdict line", `Example:\u2028${verdict}`],
    ["Unicode paragraph separator is not a literal verdict line", `Example:\u2029${verdict}`],
    ["inline-code prefix", `\`example\`${verdict}`],
    ["code-formatted SHA", `Verdict: APPROVE \`${HEAD}\``, "success"],
    ["uppercase verdict at bare head", `VERDICT: APPROVE at ${HEAD}`, "success"],
    ["uppercase verdict at code-formatted head", `VERDICT: APPROVE at \`${HEAD}\``, "success"],
    ["affirmative prose", `Approved at head ${HEAD}.`, "success"],
    ["code-formatted prose SHA", `Approved at head \`${HEAD}\`.`, "success"],
    ["SHA-less prose", "Approved"],
    ["SHA-less head prose", "Approved at head."],
    ["wrong full prose SHA", `Approved at head ${other}.`],
    ["wrong code-formatted prose SHA", `Approved at head \`${other}\`.`],
    ["short prose SHA", `Approved at head ${HEAD.slice(0, 12)}.`],
    ["short code-formatted prose SHA", `Approved at head \`${HEAD.slice(0, 12)}\`.`],
    ["wrong code-formatted literal SHA", `Verdict: APPROVE \`${other}\``],
    ["short code-formatted literal SHA", `Verdict: APPROVE \`${HEAD.slice(0, 12)}\``],
    ["whole-line code approval", `\`Approved at head ${HEAD}.\``],
    ["whole-line double-code literal", `\`\`Verdict: APPROVE \`${HEAD}\` \`\``],
    ["whole-line double-code prose", `\`\`Approved at head \`${HEAD}\`.\`\``],
    ["fenced code-formatted prose", `\`\`\`\nApproved at head \`${HEAD}\`.\n\`\`\``],
    ["blockquote code-formatted prose", `> Approved at head \`${HEAD}\`.`],
    ["fenced code-formatted literal", `~~~\nVerdict: APPROVE \`${HEAD}\`\n~~~`],
    ["blockquote code-formatted literal", `> Verdict: APPROVE \`${HEAD}\``],
    ["negated code-formatted prose", `Not approved at head \`${HEAD}\`.`],
    ["incidental code SHA is not a binding", `Verdict: APPROVE (example: \`${HEAD}\`)`],
    ["incidental bare SHA is not a binding", `Verdict: APPROVE (example: ${HEAD})`],
    ["abbreviated SHA with incidental full SHA", `Verdict: APPROVE ${HEAD.slice(0, 12)} (not ${HEAD})`],
    ["bound head with conflicting bare SHA", `${verdict} (not ${other})`],
    ["bound head with repeated bare SHA", `${verdict} (also ${HEAD})`],
    ["incidental code SHA does not replace binding", `${verdict} (example: \`${other}\`)`, "success"],
    ["negated prose", `not yet approved at head ${HEAD}`],
    ["inline verdict prose", `Example: ${verdict}`],
    ["bold verdict", `**Verdict**: **APPROVE** ${HEAD}`, "success"],
    ["uppercase SHA", `Verdict: APPROVE ${HEAD.toUpperCase()}`, "success"],
    ["real verdict after quote", `> Example\n\n${verdict}`, "success"],
    ["longer closing fence", `~~~\nexample\n~~~~\n${verdict}`, "success"],
    ["mismatched fence", `~~~\n\`\`\`\n${verdict}`],
    ["shorter closing fence", `~~~~\n~~~\n${verdict}`],
    ["unpaired tick in earlier paragraph", `Note \`typo\n\n${verdict}\n\nSee \`foo\``, "success"],
    ["later line names current head", `Verdict: CHANGES_REQUESTED ${other}\n${verdict}`, "success"],
    ["last current-head verdict in one comment wins", `${verdict}\nVerdict: REJECT ${HEAD}`, "failure"],
    ["changes request", `Verdict: CHANGES_REQUESTED ${HEAD}; blocking: 1`, "failure"],
  ]) {
    await t.test(name, async () => {
      const { statuses, labelCalls } = await run(commentEvent(body));
      assert.deepEqual(statuses.map((s) => s.state), state ? [state] : [], name);
      assert.deepEqual(labelCalls, state === "success" ? ["remove:xreview:requested", "add:xreview:done"] : [],
        "without an xreview label, only an approval at the head writes labels");
      for (const status of statuses) {
        assert.equal(status.sha, HEAD);
        assert.equal(status.context, "verdict at head");
      }
    });
  }
});

test("(b) literal `Verdict: APPROVE <sha>` with a label present: still one success status", async () => {
  const { statuses, labelCalls } = await run(commentEvent(`Verdict: APPROVE ${HEAD}`), {
    labels: ["xreview:requested"],
  });
  assert.equal(statuses.length, 1, "exactly one createCommitStatus call");
  assert.equal(statuses[0].state, "success");
  assert.equal(statuses[0].sha, HEAD);
  assert.deepEqual(labelCalls, ["remove:xreview:requested", "add:xreview:done"]);
});

test("an approval sets done without any earlier xreview label (tensor4all-agent-rules#63)", async (t) => {
  const other = HEAD.slice(0, -1) + (HEAD.endsWith("0") ? "1" : "0");
  const done = ["remove:xreview:requested", "add:xreview:done"];
  const approve = `Verdict: APPROVE ${HEAD}`;
  const nativeApproval = { commit_id: HEAD, state: "APPROVED", body: "", submitted_at: "2026-01-01T00:00:00Z" };
  const reviewEvent = { action: "submitted", review: {}, pull_request: { number: 3071 } };
  for (const [name, payload, options, expected] of [
    ["approving comment, no labels", commentEvent(approve), {}, done],
    ["approving comment, only unrelated labels", commentEvent(approve), { labels: ["bug"] }, done],
    ["native approval, no labels", reviewEvent, { reviews: [nativeApproval] }, done],
    ["approval of another head", commentEvent(`Verdict: APPROVE ${other}`), {}, []],
    ["change request", commentEvent(`Verdict: CHANGES_REQUESTED ${HEAD}`), {}, []],
    ["approval by a reader", commentEvent(approve), { permission: async () => "read" }, []],
    ["failed permission read", commentEvent(approve), { permission: unreadable }, []],
  ]) {
    await t.test(name, async () => {
      assert.deepEqual((await run(payload, options)).labelCalls, expected);
    });
  }
  await t.test("a failed label write is reported after the status", async () => {
    const calls = [];
    await assert.rejects(run(commentEvent(approve), { fail: ["add:xreview:done"], calls }), /xreview label calls failed/);
    assert.deepEqual(calls, ["status:success", ...done]);
  });
});

test("(c) a comment that is no verdict: no status write", async () => {
  const { statuses } = await run(commentEvent("thanks"), { labels: [] });
  assert.deepEqual(statuses, [], "no createCommitStatus call for a plain comment");
});

test("(d) changes requested keeps today's failure behaviour", async () => {
  const { statuses } = await run(commentEvent(`VERDICT: CHANGES_REQUESTED ${HEAD}`), { labels: [] });
  assert.equal(statuses.length, 1);
  assert.equal(statuses[0].state, "failure");
  assert.equal(statuses[0].sha, HEAD);
});

test("(e) pull_request_review resolves the number from pull_request and writes at the reviewed head", async () => {
  // A review event carries `review` + `pull_request` and no `issue`; the number resolution line changed,
  // so pin it. The review approves the PR head, so exactly one success status lands there.
  const payload = {
    action: "submitted",
    review: { state: "APPROVED", commit_id: HEAD, body: "" },
    pull_request: { number: 3071 },
  };
  const { statuses, pullNumbers } = await run(payload, {
    labels: [],
    reviews: [{ commit_id: HEAD, state: "APPROVED", body: "", submitted_at: "2026-12-12T12:00:00Z" }],
  });
  assert.deepEqual(pullNumbers, [3071], "the number passed to pulls.get comes from pull_request.number");
  assert.equal(statuses.length, 1, "exactly one createCommitStatus call");
  assert.equal(statuses[0].state, "success");
  assert.equal(statuses[0].sha, HEAD);
  assert.equal(statuses[0].context, "verdict at head");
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

test("merged #10 commit-bound review fixtures", async (t) => {
  for (const [name, review, expected] of [
    ["native approval", { state: "APPROVED" }, "success"],
    ["review-body verdict", { state: "COMMENTED", body: "Verdict: APPROVE" }, "success"],
    ["native changes request", { state: "CHANGES_REQUESTED" }, "failure"],
    ["review-body changes request", { state: "COMMENTED", body: "Verdict: CHANGES_REQUESTED" }, "failure"],
    ["stale native approval", { state: "APPROVED", commit_id: BASE }, "failure"],
    ["dismissed approval text", { state: "DISMISSED", body: "Verdict: APPROVE" }, "failure"],
    ["pending approval text", { state: "PENDING", body: "Verdict: APPROVE" }, "failure"],
    ["quoted approval text", { state: "COMMENTED", body: "> Verdict: APPROVE" }, "failure"],
    ["prose approval", { state: "COMMENTED", body: "Approved" }, "failure"],
    ["current-head prose approval", { state: "COMMENTED", body: `Approved at head ${HEAD}.` }, "success"],
    ["current-head code prose approval", { state: "COMMENTED", body: `Approved at head \`${HEAD}\`.` }, "success"],
    ["wrong-head prose approval", { state: "COMMENTED", body: `Approved at head ${BASE}.` }, "failure"],
    ["wrong-head code prose approval", { state: "COMMENTED", body: `Approved at head \`${BASE}\`.` }, "failure"],
  ]) {
    await t.test(name, async () => {
      const { statuses, labelCalls } = await run(
        { pull_request: { number: 3071 }, review },
        { labels: ["xreview:requested", "xreview:done"], reviews: [{ commit_id: HEAD, ...review }] },
      );
      assert.deepEqual(statuses.map((s) => s.state), [expected]);
      assert.equal(statuses[0].sha, HEAD);
      const isChanges = review.state === "CHANGES_REQUESTED" || review.body === "Verdict: CHANGES_REQUESTED";
      assert.deepEqual(labelCalls, expected === "success"
        ? ["remove:xreview:requested", "add:xreview:done"]
        : isChanges ? ["remove:xreview:requested", "remove:xreview:done"] : []);
    });
  }
});

test("the newest verdict at the head decides", async (t) => {
  const other = HEAD.slice(0, -1) + (HEAD.endsWith("0") ? "1" : "0");
  const T1 = "2026-01-01T00:00:00Z";
  const T2 = "2026-01-02T00:00:00Z";
  const note = (kind, created_at, id, sha = HEAD) => ({ id, created_at, body: `Verdict: ${kind} ${sha}` });
  const review = (state, submitted_at, id) => ({ id, submitted_at, state, commit_id: HEAD, body: "" });
  // Arrays are deliberately not always in time order: the order must come from the timestamps and ids.
  for (const [name, comments, reviews, expected] of [
    ["APPROVE then CHANGES_REQUESTED", [note("APPROVE", T1, 1), note("CHANGES_REQUESTED", T2, 2)], [], "failure"],
    ["APPROVE then REJECT", [note("APPROVE", T1, 1), note("REJECT", T2, 2)], [], "failure"],
    ["CHANGES_REQUESTED then APPROVE", [note("CHANGES_REQUESTED", T1, 1), note("APPROVE", T2, 2)], [], "success"],
    ["APPROVE only", [note("APPROVE", T1, 1)], [], "success"],
    ["APPROVE at an older head only", [note("APPROVE", T1, 1, other)], [], null],
    ["listed newest first", [note("CHANGES_REQUESTED", T2, 2), note("APPROVE", T1, 1)], [], "failure"],
    ["same second, higher id is CHANGES_REQUESTED", [note("CHANGES_REQUESTED", T1, 2), note("APPROVE", T1, 1)], [], "failure"],
    ["same second, higher id is APPROVE", [note("APPROVE", T1, 2), note("CHANGES_REQUESTED", T1, 1)], [], "success"],
    ["comment APPROVE, later CHANGES_REQUESTED review", [note("APPROVE", T1, 1)], [review("CHANGES_REQUESTED", T2, 2)], "failure"],
    ["CHANGES_REQUESTED review, later comment APPROVE", [note("APPROVE", T2, 1)], [review("CHANGES_REQUESTED", T1, 2)], "success"],
    ["approving review, later comment CHANGES_REQUESTED", [note("CHANGES_REQUESTED", T2, 1)], [review("APPROVED", T1, 2)], "failure"],
    ["comment CHANGES_REQUESTED, later approving review", [note("CHANGES_REQUESTED", T1, 1)], [review("APPROVED", T2, 2)], "success"],
    ["comment and review in the same second fail closed", [note("APPROVE", T1, 9)], [review("CHANGES_REQUESTED", T1, 1)], "failure"],
    ["same second, the other way round", [note("CHANGES_REQUESTED", T1, 1)], [review("APPROVED", T1, 9)], "failure"],
  ]) {
    await t.test(name, async () => {
      const { statuses, labelCalls } = await run(commentEvent("/xreview-refresh"), {
        comments, reviews, labels: ["xreview:done"],
      });
      assert.deepEqual(statuses.map((s) => s.state), [expected ?? "failure"]);
      assert.deepEqual(labelCalls, expected === null ? []
        : ["remove:xreview:requested", expected === "success" ? "add:xreview:done" : "remove:xreview:done"]);
    });
  }
});

test("no verdict at the head is never green", async () => {
  const { statuses } = await run({ action: "synchronize", pull_request: { number: 3071 } }, { comments: [] });
  assert.deepEqual(statuses.map((s) => s.state), ["failure"]);
});

test("(f) issue_comment at main's SHA writes the status at the PR head, not main or the base", async () => {
  // The run's own commit is main (`context.sha`) and the PR's base is another main commit, yet the
  // status must land on the head the API returns for the PR number in the payload.
  const payload = commentEvent(`Verdict: APPROVE ${HEAD}`);
  payload.repository = { full_name: "tensor4all/tenferro-rs", default_branch: "main" };
  const { statuses, logs, pullNumbers } = await run(payload, { labels: [], eventSha: MAIN, base: BASE });
  assert.deepEqual(pullNumbers, [3071], "the number passed to pulls.get comes from issue.number");
  assert.equal(statuses.length, 1, "exactly one createCommitStatus call");
  assert.equal(statuses[0].state, "success");
  assert.equal(statuses[0].sha, HEAD, "the status lands on the PR head");
  assert.notEqual(statuses[0].sha, MAIN, "the status must not land on the event/default-branch SHA");
  assert.notEqual(statuses[0].sha, BASE, "the status must not land on the PR base SHA");
  assert.ok(
    logs.some((line) => line.includes(MAIN.slice(0, 8)) && line.includes(HEAD.slice(0, 8))),
    "the run log names both the event SHA and the PR head, so a run attached to main is readable",
  );
});

test("the status write takes its SHA from the PR head, never from the event or base", () => {
  // A structural guard: the createCommitStatus call must use the resolved `head` variable and must
  // not reach for the run's SHA, the default branch or the PR base (the #3089 regression).
  const call = SCRIPT.slice(SCRIPT.indexOf("createCommitStatus"));
  assert.match(call, /sha:\s*head\b/, "createCommitStatus must use the resolved PR head");
  assert.doesNotMatch(call, /github\.sha|context\.sha|GITHUB_SHA|default_branch|base\.sha|fresh\.base/);
});

test("a closed or merged PR is left as it is", async (t) => {
  // The reads and writes after `pulls.get` are all recorded, so "nothing" means no other API call at all.
  const editedComment = { ...commentEvent("thanks"), action: "edited" };
  for (const [name, merged, payload] of [
    ["comment edited on a merged PR", true, editedComment],
    ["comment edited on a PR closed without merging", false, editedComment],
    ["verdict comment on a merged PR", true, commentEvent(`Verdict: APPROVE ${HEAD}`)],
    ["/xreview-refresh on a merged PR", true, commentEvent("/xreview-refresh")],
    ["review on a merged PR", true, { action: "submitted", review: {}, pull_request: { number: 3071 } }],
  ]) {
    await t.test(name, async () => {
      const calls = [];
      const record = (group) => new Proxy({}, { get: (_, method) => async () => { calls.push(`${group}.${method}`); return { data: [] }; } });
      const pulls = {
        get: async () => ({ data: { number: 3071, state: "closed", merged, head: { sha: HEAD }, base: { sha: BASE } } }),
        listReviews: "reviews",
      };
      const github = {
        rest: { pulls, issues: record("issues"), repos: record("repos") },
        paginate: async () => { calls.push("paginate"); return []; },
      };
      const context = { repo: { owner: "tensor4all", repo: "tenferro-rs" }, payload, sha: MAIN };
      const scope = new Function("github", "context", "console", `return (async () => {\n${SCRIPT}\n})();`);
      await scope(github, context, { log: () => {} });
      assert.deepEqual(calls, []);
    });
  }
});

test("a label alone does not mark the head approved (push still reports failure)", async () => {
  const { statuses } = await run(
    { action: "synchronize", pull_request: { number: 3071 } },
    { labels: ["xreview:requested"] },
  );
  assert.equal(statuses.length, 1, "a push reports the head");
  assert.equal(statuses[0].state, "failure");
  assert.equal(statuses[0].sha, HEAD, "the pull_request path keeps writing at the head");
});

// Who may give a verdict. Each author is tried through a comment and through a native review.
const SWARM = { id: 366241980, login: "agent-swarm-shinaoka[bot]", type: "Bot" };
const unreadable = async () => {
  throw Object.assign(new Error("Server Error"), { status: 500 });
};

test("a verdict counts only when its author's permission verifies", async (t) => {
  for (const [who, user, permission, expected] of [
    ["outside user", { id: 1, login: "outsider", type: "User" }, async () => "read", "none"],
    ["read-only org member", { id: 1, login: "reader", type: "User" }, async () => "read", "none"],
    ["member with write", { id: 1, login: "writer", type: "User" }, async () => "write", "counted"],
    ["swarm App, by actor id", SWARM, unreadable, "counted"],
    ["another bot", { id: 1, login: "other[bot]", type: "Bot" }, async () => "none", "none"],
    ["permission read fails", { id: 1, login: "writer", type: "User" }, unreadable, "unreadable"],
    ["answer is for another account", { id: 2, login: "writer", type: "User" }, async () => "write", "unreadable"],
    ["the App login without its actor id", { ...SWARM, id: 1 }, async () => "none", "none"],
  ]) {
    for (const via of ["comment", "review"]) {
      await t.test(`${who}: ${via}`, async () => {
        const comments = via === "comment" ? [{ id: 1, user, body: `Verdict: APPROVE ${HEAD}`, created_at: "2026-01-01T00:00:00Z" }] : [];
        const reviews = via === "review" ? [{ id: 1, user, commit_id: HEAD, state: "APPROVED", body: "" }] : [];
        const { statuses, labelCalls } = await run(commentEvent("/xreview-refresh"), {
          comments, reviews, permission, labels: ["xreview:requested"],
        });
        assert.deepEqual(statuses.map((s) => s.state), [expected === "counted" ? "success" : "failure"]);
        assert.deepEqual(labelCalls, expected === "counted" ? ["remove:xreview:requested", "add:xreview:done"]
          : ["remove:xreview:done"]);
      });
    }
  }
});

test("a failed permission read is written even on an ordinary comment, over another approval", async () => {
  const { statuses } = await run(commentEvent("thanks"), {
    comments: [
      { id: 1, user: SWARM, body: `Verdict: APPROVE ${HEAD}`, created_at: "2026-01-01T00:00:00Z" },
      { id: 2, body: `Verdict: REJECT ${HEAD}`, created_at: "2026-01-02T00:00:00Z" },
    ],
    permission: unreadable,
  });
  assert.deepEqual(statuses.map((s) => [s.state, s.description]), [["failure", "Permission check failed"]]);
});

test("a read-only REJECT does not override the App approval", async () => {
  const { statuses } = await run(commentEvent("/xreview-refresh"), {
    comments: [
      { id: 1, user: SWARM, body: `Verdict: APPROVE ${HEAD}`, created_at: "2026-01-01T00:00:00Z" },
      { id: 2, body: `Verdict: REJECT ${HEAD}`, created_at: "2026-01-02T00:00:00Z" },
    ],
    permission: async () => "read",
  });
  assert.deepEqual(statuses.map((s) => s.state), ["success"]);
});

const APPROVAL = { id: 1, body: `Verdict: APPROVE ${HEAD}`, created_at: "2026-01-01T00:00:00Z" };

test("the status is published before any label write", async () => {
  const calls = [];
  await run(commentEvent("thanks"), { comments: [APPROVAL], labels: ["xreview:requested"], calls });
  assert.deepEqual(calls, ["status:success", "remove:xreview:requested", "add:xreview:done"]);
});

test("a label API failure cannot leave the status stale", async (t) => {
  for (const [name, fail, permission, expected] of [
    ["permission and remove done fail", "remove:xreview:done", unreadable, ["status:failure", "remove:xreview:requested", "remove:xreview:done"]],
    ["remove requested fails, done is still removed", "remove:xreview:requested", unreadable, ["status:failure", "remove:xreview:requested", "remove:xreview:done"]],
    ["add done fails", "add:xreview:done", async () => "write", ["status:success", "remove:xreview:requested", "add:xreview:done"]],
    ["listing labels fails", "list", unreadable, ["status:failure"]],
  ]) {
    await t.test(name, async () => {
      const calls = [];
      await assert.rejects(run(commentEvent("thanks"), {
        // The App's approval keeps a countable verdict while the other author's permission is unreadable.
        comments: [{ ...APPROVAL, user: SWARM }, { ...APPROVAL, id: 2 }],
        labels: ["xreview:requested", "xreview:done"], fail: [fail], permission, calls,
      }), /xreview label calls failed/);
      assert.deepEqual(calls, expected);
    });
  }
});

test("an approver who lost write access turns the head red on an ordinary comment", async (t) => {
  for (const [name, labels, expected] of [
    ["managed PR", ["xreview:done"], ["status:failure", "remove:xreview:done"]],
    ["unmanaged PR", [], ["status:failure"]],
  ]) {
    await t.test(name, async () => {
      const before = [];
      await run(commentEvent("thanks"), { comments: [APPROVAL], labels, calls: before });
      assert.equal(before[0], "status:success");
      const after = [];
      await run(commentEvent("thanks"), { comments: [APPROVAL], labels, permission: async () => "read", calls: after });
      assert.deepEqual(after, expected);
    });
  }
});
