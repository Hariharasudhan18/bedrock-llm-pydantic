"""
Structured JSON from Bedrock (Anthropic Claude Sonnet) via tool use.
"""
import boto3
import json
from pydantic import BaseModel


class MyStructuredResponse(BaseModel):
    summary: str
    topics: list[str]
    sentiment: str | None = None


def get_structured_response(user_text: str) -> MyStructuredResponse:
    client = boto3.client("bedrock-runtime")
    model_id = "anthropic.claude-3-5-sonnet-20241022-v2:0"

    tool_schema = {
        "tool_use": {
            "name": "return_structured_response",
            "description": "Return the structured analysis.",
            "input_schema": MyStructuredResponse.model_json_schema(),
        }
    }

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": f"Analyze this text and return summary, topics, and sentiment: '{user_text}'",
            }
        ],
        "tools": [tool_schema],
        "tool_choice": {"type": "tool", "name": "return_structured_response"},
    }

    response = client.invoke_model(modelId=model_id, body=json.dumps(body))
    result = json.loads(response["body"].read())

    for block in result.get("content", []):
        if block.get("type") == "tool_use" and block.get("name") == "return_structured_response":
            raw = block.get("input", {})
            if isinstance(raw, str):
                raw = json.loads(raw)
            return MyStructuredResponse.model_validate(raw)

    raise ValueError("No tool_use block in response")


if __name__ == "__main__":
    sample = "Python is great for ML. Many teams use it in production."
    out = get_structured_response(sample)
    print(out.model_dump_json(indent=2))
