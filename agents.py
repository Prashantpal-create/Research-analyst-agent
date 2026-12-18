import os
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from tools import web_search, scrape_url    # That Tools are import from tools.py

from dotenv import load_dotenv
load_dotenv(override=True)

os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

from langchain.chat_models import init_chat_model

groq_model = init_chat_model(
    model="openai/gpt-oss-20b",
    temp = 0,
    model_provider="groq",
    api_key=os.getenv("GROQ_API_KEY")
)
gemini_model = init_chat_model(
    model="gemini-3.5-flash-lite",
    temp = 0,
    model_provider="google_genai",
    api_key=os.getenv("GOOGLE_API_KEY")
)
llm = groq_model.with_fallbacks([gemini_model])                               # LLM Fallback Mechanism

# 1st Agent
def build_search_agent():
    return create_agent(
        model = llm,
        tools = [web_search]
    )

# 2nd Agent
def build_reader_agent():
    return create_agent(
        model = llm,
        tools = [scrape_url]
    )

# Writer chain
write_prompt = ChatPromptTemplate.from_messages([

    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
])


writer_chain = write_prompt | llm | StrOutputParser()

# Critic_chain

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/100

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()
