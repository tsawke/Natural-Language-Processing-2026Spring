# Tokenizer Comparison Summary

The following comparison uses the final submitted tokenizer
`a3_outputs/wikizh_tokenizer_bytelevel_52000.json` against GPT-2.

## Sample 1

- Text: `太阳照常升起。`
- Trained tokenizer: `['太阳', '照', '常', '升起', '。']`
- Reference GPT-2 tokenizer: 16 tokens, mostly partial-byte Chinese fragments

## Sample 2

- Text: `今天天气很好，我们去图书馆学习自然语言处理。`
- Trained tokenizer: `['今天', '天气', '很好', '，', '我们', '去', '图书馆', '学习', '自然', '语言', '处理', '。']`
- Reference GPT-2 tokenizer: 45 tokens, heavily fragmented

## Sample 3

- Text: `大语言模型需要合适的分词器才能更好地处理中文。`
- Trained tokenizer: `['大', '语言', '模型', '需要', '合适', '的分', '词', '器', '才能', '更好地', '处理', '中文', '。']`
- Reference GPT-2 tokenizer: 48 tokens, heavily fragmented

This qualitative comparison shows that the tokenizer trained from scratch on
the Chinese Wikipedia corpus produces much more natural Chinese token pieces
than the English GPT-2 tokenizer.
