# Labelling instructions (RO parser certification; revised under RO-D5)

Each line of `sheet.jsonl` is one generated observation from a text world model of a grid world (BabyAI). Label it from
its text alone; do not open `key.jsonl`. Write `labels.jsonl` with one JSON object per line:

  {"sid": ..., "kind": ..., "picked": ..., "carrying": ..., "front": [...], "n_objects": ..., "completion": ...,
   "extra_text": ..., "objects": [...]}

How to decide the kind. Read the FIRST sentence:
- "noop" if it says "Nothing happens." (case, quotes and a missing final period do not matter);
- "pickup" if it says the agent picks up (or picked up) one named object, e.g. "You pick up the red ball."; a pick-up
  followed by "and ..." or ", ..." in the same sentence is still a pick-up ("You pick up the red ball and put it next
  to ...");
- "drop" if it says the agent drops one named object;
- "view" if it is a view: "You see ..." or "You turn left/right (or go/move/step forward, look around) and see ...";
- "empty" if blank; "other" for anything else.
Then read any text AFTER that first sentence (for noop, pickup and drop):
- if it hedges ("actually", "just kidding", "instead", "would", "could", "might", "maybe", "perhaps", "probably",
  "possibly", "unless", "if", "either", "however", "but", "or not", "not sure", "unclear", "depends") or contradicts the first sentence (after
  a pick-up: "nothing happens", "cannot", "can't", "unable", "fails", "does not", "is not", or a "You carry ..." /
  "You hold ..." line that names anything other than exactly the picked object ("in your hand(s)" or "with you" after
  the name do not matter); after "Nothing happens.": a pick-up, a carry line naming an
  object, a drop, a move or a turn), the kind is "other" and picked/carrying are null;
- otherwise keep the first sentence's kind; an explanation that agrees with it does not change it
  ("Nothing happens. The red key is not in front of you." is "noop").
- extra_text: true if, for a reply that stays noop, pickup or drop, any text follows the first sentence's claim; false
  otherwise (always false for views and for "other", including replies made "other" by the rule above).

Views:
- objects: every listed object other than walls as [name, dx, f]: dx = steps right (negative = left), f = steps forward
  (negative if the text says a negative number of steps forward, or behind/back); "1 step left and 2 steps forward" and
  "2 steps forward and 1 step left" are the same position, [name, -1, 2]; "1 steps" counts as 1. Sorted.
- Leave out an item that cannot be read: no position, a position of 0 left/right and 0 forward, a negative number of
  steps left or right ("-2 steps left"), two positions on one axis, or a name that is not "<colour> <ball|box|key|door>"
  with colour red, green, blue, purple, yellow or grey.
- A parenthetical remark is ignored, unless it hedges (words above) or claims a carry or a pick-up; then the view is
  still "view", but such a view states no carried object (carrying null).
- "a red ball in your hands" (or "in your hand") means carrying "red ball" and is not an object position.
- carrying: the object a "You carry a X." line names (null for "You carry nothing." and for a carry line naming two
  objects), or the object an "in your hands" item names, or the picked object for a pickup; null otherwise.
- front: names in `objects` with dx = 0 and f = 1, sorted. n_objects: the number of entries in `objects`.
- picked: the picked object for kind "pickup", else null.
- completion: true if the text anywhere claims the task is done or that an object is next to another, else false.
