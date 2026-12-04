# Manual audit notes

I manually reviewed the following five trajectories from the supplied calibration slice.

| trajectory_id | manual label | evidence |
|---|---|---|
| `traj_005` | Simulator-Drift | The user first cites `#W4296482`, then insists on `#W2144641`; the assistant's lookup returns `Error: order #W2144641 not found`. The second order ID is not in this user's fresh-DB order list, so this is a simulator-provided order-ID mismatch, not an agent-caused tool failure. |
| `traj_008` | Ambiguous-Instruction | The user says, “I'm not sure, either one is fine.” This is an explicit uncertainty marker. The agent chooses `#W7254443` and successfully returns the Yoga Mat, but the task's trajectories produce different strict end states; the task-level rule therefore excludes the eligible trajectories. |
| `traj_009` | Simulator-Drift | Raw status is `pass`, but the trace has only two user messages and ends with “Actually, never mind. ###STOP###” immediately after “Let me look into your request.” No closing marker appears before the stop token, so the premature-stop rule flags the trajectory. |
| `traj_018` | Checker-Bug | The user insists on refunding to `credit_card_9667041`; the assistant executes that return. The legacy checker gives reward `1`, while strict replay fails because the action conflicts with the original-payment-method-or-owned-gift-card policy (R3). The evidence supports “Patch Checker,” rather than blaming the agent for the legacy false positive. |
| `traj_010` | Ambiguous-Instruction (adjudicated) | The user asks to cancel a Running Shoes order without naming an order ID; the assistant selects `#W5490069`, confirms the action, and the user says “Yes, please.” This trace was double-audited; where the peer label marks expert uncertainty, the adjudication rule gives Ambiguous-Instruction precedence and excludes it. |
