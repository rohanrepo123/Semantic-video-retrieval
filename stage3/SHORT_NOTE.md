# Stage 3 note

I tested whether CLIP’s top score could tell us when a query had no match. I set the cutoff using four queries, then checked the other sixteen separately. It rejected some false matches, but also discarded real ones. The helmet query still passed even though the frame showed no helmet. One score is not enough to tell a weak match from a wrong detail. I kept this as a negative result and saved the cutoff and per-query outcomes alongside it.
