from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="llama3.2", base_url="http://localhost:11434")

template = """
You are an expert in stock investment products. Especially in fund certificate investment.

Here are the Equity Fund reports: {reports}

Here is the question to answer: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

while True:
    print("\n\n-------------------------------")
    question = input("Ask your question (q to quit): ")
    print("\n\n")
    if question == "q":
        break

    reports = retriever.invoke(question)
    result = chain.invoke({"reports": reports, "question": question})
    print(result)

# What is the trend of HPG stock in the fund portfolio?
# List top 5 shares with most fluctuation in the reports 