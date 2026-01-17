from transformers import pipeline
from langchain_core.prompts import ChatPromptTemplate

def create_rag_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_length=512
    )

    prompt = ChatPromptTemplate.from_template(
        """
        Context:
        {context}

        Question:
        {question}

        Answer clearly using only the context:
        """
    )

    def rag_pipeline(question):
        docs = retriever.invoke(question)
        context = "\n\n".join(d.page_content for d in docs)

        final_prompt = prompt.format(
            context=context,
            question=question
        )

        output = llm(final_prompt)
        return output[0]["generated_text"]

    return rag_pipeline
