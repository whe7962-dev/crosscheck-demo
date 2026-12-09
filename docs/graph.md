# 流程图（由 LangGraph 自动生成）

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	mask(mask)
	chunk(chunk)
	extract(extract)
	compare(compare)
	verify(verify)
	review(review)
	report(report)
	__end__([<p>__end__</p>]):::last
	__start__ --> mask;
	chunk --> extract;
	compare --> verify;
	extract --> compare;
	mask --> chunk;
	review --> report;
	verify -.-> compare;
	verify -.-> review;
	report --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
