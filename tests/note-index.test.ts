import { NoteIndex } from "../src/notes/search/noteIndex";
import { openOptions } from "../src/notes/search/useSearch";
import { blend, nearest } from "../src/notes/search/blend";
import { eq } from "./check";

const indexOf = (texts: Record<string, string>, unread: string[] = []) => {
  const index = new NoteIndex();
  index.setPages([...Object.keys(texts), ...unread]);
  index.setTexts(Object.entries(texts));
  return index;
};
const paths = (index: NoteIndex, q: string) => index.search(q).map((h) => h.path);

console.log("\nwhich notes");
eq("a name match ranks above a text match", paths(indexOf({ "Other.md": "the plan is here", "Plan.md": "something else" }), "plan"), ["Plan.md", "Other.md"]);
eq("both words above one repeated", paths(indexOf({ "A.md": "sync sync sync", "B.md": "sync and conflict" }), "sync conflict"), ["B.md", "A.md"]);
eq("a folder's name", paths(indexOf({ "Work/A.md": "x", "B.md": "y" }), "work"), ["Work/A.md"]);
eq("found by name before it is read", indexOf({}, ["Plan.md"]).search("plan"), [{ path: "Plan.md", passage: null }]);
eq("the middle of a name", paths(indexOf({ "Conflict.md": "x", "B.md": "conflict" }), "flict"), ["Conflict.md"]);
eq("nothing typed", paths(indexOf({ "A.md": "x" }), "  "), []);
eq("at most as many as asked for", indexOf({ "A.md": "x", "B.md": "x" }).search("x", 1).length, 1);

console.log("\nstaying current");
{
  const index = indexOf({ "A.md": "old words" });
  eq("before", paths(index, "old"), ["A.md"]);
  const version = index.version;
  index.setTexts([["A.md", "new words"]]);
  eq("new text replaces the old", [paths(index, "old"), paths(index, "new")], [[], ["A.md"]]);
  eq("the version moves on", index.version > version, true);
  const same = index.version;
  index.setTexts([["A.md", "new words"]]);
  eq("but not for the same text", index.version, same);
  index.setPages(["B.md"]);
  eq("a page no longer listed is gone", paths(index, "new"), []);
}

console.log("\npassages");
const passage = (path: string, raw: string, q: string) => {
  const p = indexOf({ [path]: raw }).search(q)[0]?.passage;
  return p && { text: p.text, found: p.matches.map((m) => p.text.slice(m.from, m.to)) };
};
eq("without Markdown", passage("A.md", "## Plan\n\n**sync** the [notes](https://x.com)", "sync"), { text: "sync the notes", found: ["sync"] });
eq("a link's address is still shown", passage("A.md", "the [notes](https://x.com)", "x")?.found, ["x"]);
eq("name only", passage("Plan.md", "something", "plan"), null);
const long = passage("A.md", `${"before ".repeat(50)}needle ${"after ".repeat(50)}`, "needle")!;
eq("cut around the match", [long.found, long.text.length < 190, long.text.startsWith("…"), long.text.endsWith("…")], [["needle"], true, true, true]);
eq("cut between words", /^…before .* after…$/.test(long.text), true);

console.log("\ncanvases");
const canvas = JSON.stringify({
  nodes: [
    { id: "1", type: "text", x: 0, y: 0, width: 1, height: 1, text: "ship the beta" },
    { id: "2", type: "group", x: 0, y: 0, width: 1, height: 1, label: "Roadmap" },
  ],
  edges: [],
});
eq("by a card's text", passage("Board.canvas", canvas, "beta"), { text: "ship the beta", found: ["beta"] });
eq("by a group's label", passage("Board.canvas", canvas, "roadmap")?.text, "Roadmap");
eq("not by its file format", passage("Board.canvas", canvas, "width"), undefined);
eq("a broken one by name only", passage("Board.canvas", "{oops", "board"), null);
eq("a broken one's text is not searched", passage("Board.canvas", "{oops", "oops"), undefined);

console.log("\nopening a result");
{
  const index = indexOf({ "Plan.md": "nothing", "A.md": "the plan" });
  const [byName, byText] = index.search("plan");
  eq("found by name only: just opens", openOptions(byName, "plan"), {});
  eq("found in the text: with find", openOptions(byText, " plan "), { find: "plan" });
}

console.log("\nby meaning");
{
  const near = (path: string, score: number, line = 0) => ({ path, score, line });
  eq("near enough, nearest first", nearest([near("A.md", 0.31), near("B.md", 0.5), near("C.md", 0.29)]).map((n) => n.path), ["B.md", "A.md"]);
  eq("at most ten", nearest(Array.from({ length: 12 }, (_, i) => near(`${i}.md`, 0.5))).length, 10);
  eq("high in both comes first", blend(["a", "b", "c"], ["c", "d"]), ["c", "a", "b", "d"]);
  eq("the first list wins a tie", blend(["a"], ["b"]), ["a", "b"]);

  const index = indexOf({
    "Shop.md": "---\nx: y\n---\n# List\n\nmilk and **eggs**\n\nbread",
    "Food.md": "food for the cat",
    "Diary.md": "ate food",
  });
  const search = (q: string, ...notes: ReturnType<typeof near>[]) => index.search(q, 50, notes);
  const [shop] = search("groceries", near("Shop.md", 0.5, 5));
  eq("found without any of its words", shop, { path: "Shop.md", passage: { text: "milk and eggs", matches: [] }, line: 5 });
  eq("opens at the line", openOptions(shop, "groceries"), { line: 5 });
  eq("not when it is too far off", search("groceries", near("Shop.md", 0.2)), []);
  eq("a note that is gone", search("groceries", near("Gone.md", 0.9)), []);
  eq("a line that is gone", search("groceries", near("Shop.md", 0.9, 99)), [{ path: "Shop.md", passage: null }]);
  eq("a note with that name stays first", search("food", near("Shop.md", 0.9), near("Diary.md", 0.8)).map((h) => h.path), ["Food.md", "Diary.md", "Shop.md"]);
  const [diary] = index.search("ate", 50, [near("Diary.md", 0.9)]);
  eq("all words in the passage: opens with find", openOptions(diary, "ate"), { find: "ate" });
  const [partly] = search("eating bread", near("Shop.md", 0.6, 5));
  eq("only some of them: opens at the meaning", [partly.passage?.text, partly.line], ["milk and eggs", 5]);
  eq("a line inside a paragraph starts there", indexOf({ "A.md": "one\ntwo\nthree" }).search("x", 5, [near("A.md", 0.9, 1)])[0].passage?.text, "two three");
}
