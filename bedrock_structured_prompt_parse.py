"""
Structured JSON from Bedrock (Anthropic Claude Sonnet) via prompt + parse.
"""
import boto3
import json
import re
from pydantic import BaseModel


class MyStructuredResponse(BaseModel):
    summary: str
    topics: list[str]
    sentiment: str | None = None


def get_structured_response(user_text: str) -> MyStructuredResponse:
    client = boto3.client("bedrock-runtime")
    model_id = "anthropic.claude-3-5-sonnet-20241022-v2:0"

    prompt = f"""Respond with only a single JSON object (no markdown, no explanation) with exactly this shape:
{{"summary": "...", "topics": ["...", "..."], "sentiment": "..."}}

User request: Analyze this text and return summary, topics, and sentiment: '{user_text}'
"""

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": prompt}],
    }

    response = client.invoke_model(modelId=model_id, body=json.dumps(body))
    result = json.loads(response["body"].read())

    text = ""
    for block in result.get("content", []):
        if block.get("type") == "text":
            text += block.get("text", "")

    # Strip markdown code blocks if present
    if "```" in text:
        text = re.sub(r"```(?:json)?\s*", "", text).strip().strip("`")
    parsed = json.loads(text)
    return MyStructuredResponse.model_validate(parsed)


if __name__ == "__main__":
    sample = "Python is great for ML. Many teams use it in production."
    out = get_structured_response(sample)
    print(out.model_dump_json(indent=2))
