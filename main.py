from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langsmith import traceable

load_dotenv()

MAX_ITERATIONS = 10
MODEL = "gpt-4o-mini"

# --------- Tools (langchain @tool decorator) -----------

@tool
def get_product_price(product: str) -> float:
    """
        Loop up the price of the product in the catalog
    """
    print(f"Getting product price for {product}")
    prices = {"laptop": 123.4, "smartphone": 12.34, "smartwatch": 10.2}
    return prices.get(product, 0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """
        Apply discount tier to the price and return the final price
        available tiers are bronze, silver and gold
    """
    print(f"Applying discount tier {discount_tier}")
    discount_percentages = {"bronze": 5, "silver": 10, "gold": 15}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount/100), 2)

# -------- Agent loop -------

@traceable(name="langchain agent loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools }
    llm = init_chat_model(f"openai:{MODEL}", temperature=0)
    llm_with_tool = llm.bind_tools(tools)
    print(f"Question: {question}")
    print("=="*60)

    messages = [
        SystemMessage(content = (
            "You are a helpful shopping assistant. "
            "You have access to a product catalog tool "
            "and a discount tool.\n\n"
            "STRICT RULES - you must follow these exactly:\n"
            "1. NEVER guess or assume any product price.\n"
            "You MUST call get_product_price first to get the real price.\n"
            "2. Only call apply_discount AFTER you have received "
            "a price from get_product_price. Pass the exact price "
            "returned by get_product_price - do NOT pass a made-up number.\n"
            "3. never calculate discount using math. "
            "always use the apply_discount tool.\n"
            "4. If the user doesn't given the discount tier."
            "Ask them which tier to use - do not assume.\n"
        )),
        HumanMessage(content = question),
    ]

    for iter in range(1, MAX_ITERATIONS + 1):
        print(f"Iteration {iter}")
        ai_message = llm_with_tool.invoke(messages)

        tool_calls = ai_message.tool_calls

        # if no tool calls, then it is the final answer
        if not tool_calls:
            print(f"final answer: {ai_message.content}")
            return ai_message.content

        # use only first tool call this time
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_arg = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"tool selected is {tool_name} with arg {tool_arg}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} not found")

        response = tool_to_use.invoke(tool_arg)

        print(f"response: {response}")

        messages.append(ai_message)
        messages.append(ToolMessage(content = str(response), tool_call_id = tool_call_id))

    print("Error max iterations reached without reaching the final value")
    return None



if __name__ == "__main__":
    print("Initializing the langchain environment")
    print()
    print(run_agent("What is the price of a `laptop` after applying the `gold tier` discount?"))



