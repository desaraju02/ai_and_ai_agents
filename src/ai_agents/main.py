from dotenv import load_dotenv
load_dotenv()

import os
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)




def main():
    response = llm.invoke("What is the capital of Uzbekistan?")
    print(response.content)


if __name__ == "__main__":
    main()