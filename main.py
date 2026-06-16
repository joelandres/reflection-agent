from typing import Annotated, List, TypedDict
from urllib import response

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph import add_messages

load_dotenv()

from chains import generate_chain, reflection_chain

GENERATE = "generate"
REFLECT = "reflect"

class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def generation_node(state: MessageGraph):
    res = generate_chain.invoke({"messages": state["messages"]})
    return {"messages": [res]}

def reflection_node(state: MessageGraph) -> List[BaseMessage]:
    res = reflection_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=res.content)]}

builder = StateGraph(MessageGraph)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)

def should_continue(state: MessageGraph):
    if (len(state["messages"]) > 6):
        return END
    return REFLECT

builder.add_conditional_edges(GENERATE, should_continue, {END: END, REFLECT: REFLECT})
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
print(graph.get_graph().draw_mermaid())
print(graph.get_graph().draw_ascii())

if __name__ == '__main__':
    print("Hello, LangGraph!")
    inputs = HumanMessage(
        "Several multi-agentic frameworks are competing for developer attention. "
        "Three interesting frameworks include LangGraph, Claude Agent SDK, and Swarms."
    )
    res = graph.invoke({"messages": [inputs]})

    for message in res["messages"]:
        print(f"{type(message).__name__}: {message.content}\n\n")