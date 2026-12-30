# Grounded Answering

A grounded prompt tells the model to use only the supplied context. If the context does not contain the answer, the model should say that it does not know instead of guessing.

Passages should be numbered or labelled with their source, for example [handbook.md#2]. The model can then cite the label in its answer, and the reader can open the original passage.

Keep the context short. Three to five well-chosen chunks are usually better than twenty noisy ones. Extra text adds cost and can distract the generator.

Temperature should be low for factual question answering. A low temperature makes the output more repeatable and reduces creative additions that the sources do not support.
