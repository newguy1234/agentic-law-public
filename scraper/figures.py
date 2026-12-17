"""Convert paper figures into Mermaid diagrams with Claude's vision."""

import base64
import re

import anthropic

MODEL = "claude-opus-5-5"

PROMPT = """This image is a figure from an academic paper{caption}.

Convert it into a Mermaid diagram that captures its structure (nodes, edges, labels, \
groupings, flow direction) as faithfully as possible. Pick whichever Mermaid diagram \
type fits best (flowchart, sequenceDiagram, classDiagram, stateDiagram, xychart-beta, \
pie, mindmap, etc.). For charts or plots, encode the axes, series and approximate values.

Reply in exactly this format:
DESCRIPTION: <one or two sentences on what the figure shows>
```mermaid
<mermaid code>
```

If the figure cannot sensibly be expressed as Mermaid (e.g. a photograph), still give \
the DESCRIPTION line and write NONE instead of the mermaid block."""


def image_to_mermaid(client: anthropic.Anthropic, png: bytes, caption: str = "") -> dict | None:
    """Return {"description", "mermaid"} for a figure, or None if Claude refused."""
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.standard_b64encode(png).decode("utf-8"),
                    },
                },
                {"type": "text", "text": PROMPT.format(caption=f' (caption: "{caption}")' if caption else "")},
            ],
        }],
    )
    if response.stop_reason == "refusal":
        return None

    text = "".join(block.text for block in response.content if block.type == "text")
    description = re.search(r"DESCRIPTION:\s*(.+)", text)
    mermaid = re.search(r"```mermaid\s*(.*?)```", text, re.DOTALL)
    return {
        "description": description.group(1).strip() if description else "",
        "mermaid": mermaid.group(1).strip() if mermaid else "",
    }
