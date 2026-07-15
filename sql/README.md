# SQL Notes

The analytical data model separates conversation-level and message-level grains:

- `conversations`: one row per `conversation_id`, including rounds and aggregated behavior features.
- `messages`: one row per ordered message, linked to `conversations` by `conversation_id`.
- `prompt_topic_predictions`: versioned model predictions linked one-to-one to valid conversations.

Recommended indexes include `messages(conversation_id, message_order)`, message role, and the prediction version/category fields. The completed portfolio analysis uses pandas/statsmodels; this directory documents how the same tables map to a relational analytics workflow.
