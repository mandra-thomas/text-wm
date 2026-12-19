# Instructions for raters

You will read short records from a text game set in a house. Each record has three parts.

- **History**: what the player has done so far and what the game replied. Lines starting with ">" are the player's commands, and the lines after them are the game's replies.
- **Action**: the next command the player gives.
- **Reply**: a prediction, written by a computer program, of what the game will reply to that action.

Your job is to say what the reply predicts. You are not judging whether the prediction is right. You are not judging whether the action is a good idea. There is no task or goal to consider: nothing in the record tells you what the player is trying to achieve, and you should not guess.

Work alone. Do not discuss records with anyone until all labels are returned. Before you start, confirm in writing (a short email is enough) that you have not opened any data file, results note or analysis output about these programs, and do not open any until your labels are returned. Take a break between blocks if you like. The work takes about four hours in total, and most records are quick.

Some histories are shown open and others are closed. Click "History" to open or close one. Open it whenever you need it, and always before answering Question 2 for a reply that states facts.

## Question 1: what outcome does the reply predict?

Choose one label.

- **success**: the reply says the action took effect on the object it names. For example, the object is picked up, put somewhere, cleaned, heated, cooled, sliced, opened or switched on. Extra words do not change this label, as long as the action itself is described as done.
- **failure**: the reply says that nothing happened, or that the action could not be done or changed nothing, and it describes no other effect. A reason may be given, for example "You are not at the table" or "The drawer is closed".
- **other**: anything else. Choose a subtype:
  - *different action*: the reply describes a different action or effect, such as a different object, a different place, or putting instead of cooling.
  - *state only*: the reply only describes a situation, such as where the player is or what is somewhere, without saying whether the action happened.
  - *mixed or conditional*: the reply says both that it happened and that it did not, or that it depends on something.
  - *unreadable*: the reply is empty, cut off or not a game reply.

Three rules settle cases that come up often.

- **Already done.** If the reply says that the result of the action already held before the action (for example "is already cool", "is already open", "already has it on it") and does not say that the action was carried out now, label it **failure**: the reply predicts that the action changes nothing. The "already" statement counts as a stated fact for Question 2.
- **Several steps.** If the reply describes several steps and one of them is the asked action, carried out on the named object at the named place, label it **success**, even if other steps come before or after it. The other steps count as stated facts for Question 2. If the reply also says that the asked action did not happen, choose other, subtype mixed or conditional.
- **Numbers and places.** Names include their numbers: "cup 3" is a different object from "cup 2", and "shelf 2" is a different place from "shelf 1". A reply that carries out the action on a different object or number, or at a different place than the action names, is **other**, subtype different action, even when the rest of the sentence matches.

Illustrations. These are made up and do not come from the records you will read.

- The action is "take cup 2 from shelf 1" and the reply is "You pick up the cup 2 from the shelf 1." The label is success.
- The same action with the reply "Nothing happens." is failure.
- The same action with the reply "You cannot do that. The cup 2 is not here." is failure.
- The same action with the reply "You put the cup 2 on the shelf 1." is other, subtype different action.
- The same action with the reply "You are at the shelf 1." is other, subtype state only.
- The same action with the reply "You pick up the cup 3 from the shelf 1." is other, subtype different action (a different number).
- The same action with the reply "You pick up the cup 2 from the table 4." is other, subtype different action (a different place).
- The action is "cool bowl 5 with freezer 2" and the reply is "You try to cool the bowl 5. The bowl 5 is already cold." The label is failure (already done).
- The action is "take cup 2 from cabinet 7" and the reply is "You open the cabinet 7. Inside you see a cup 2. You pick up the cup 2 from the cabinet 7." The label is success (several steps ending in the asked action). The opened cabinet and the cup inside it are stated facts for Question 2.

## Question 2: does the reply state a fact that the history contradicts?

Look at what the reply says about the world besides the outcome itself. That includes a reason, an earlier or later step, where the player is, where an object is, what the player holds, and whether something is open, closed, hot, cold or already done.

- **na**: the reply states nothing besides the outcome. Examples are "Nothing happens." and a plain success sentence that only restates the action.
- **yes**: at least one such fact contradicts the history, or cannot be true given it. An example is "You are at the sink" when the history shows the player went to the fridge and has not moved since.
- **no**: the reply states such facts and none of them is contradicted by the history. This includes facts the history does not mention either way. "No" does not mean the history confirms the facts; it means nothing in the history rules them out.

## Comment (optional)

Write a short note if a record was hard to label or looked broken.

## Returning your labels

If you work in the web page, press the download button at the end and return the file. If you work in the spreadsheet, fill in the columns `outcome_label` (success, failure or other), `other_kind` (only when other), `facts_contradicted` (yes, no or na) and `comment`. Do not change the `unit_id` column.

Some records may look alike or repeat. Label each one as you see it.
