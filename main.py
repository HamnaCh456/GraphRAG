import neo4j
from neo4j_graphrag.llm import OpenAILLM as LLM
from neo4j_graphrag.embeddings.openai import OpenAIEmbeddings as Embeddings
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.retrievers import VectorRetriever
from neo4j_graphrag.generation.graphrag import GraphRAG
from neo4j_graphrag.indexes import create_vector_index

node_labels = [
    "Person", "Location", "Organization", "Event", 
    "Date", "Role", "Document", "Achievement",
    "HistoricalEvent", "Policy", "Law"
]

rel_types = [
    "BORN_IN", "DIED_IN", "WORKED_AS", "RELATED_TO",
    "OCCURRED_IN", "INVOLVED_IN", "CREATED", "LED",
    "SUCCEEDED", "PRECEDED", "MEMBER_OF", "ATTENDED",
    "FOUNDED", "AUTHORED", "SIGNED", "IMPLEMENTED"
]


prompt_template = '''
You are a historical data analyst tasked with extracting information from documents 
and structuring it in a property graph to inform historical research Q&A.

Extract the entities (nodes) and specify their type from the following Input text.
Also extract the relationships between these nodes. The relationship direction goes from the start node to the end node. 

Return result as JSON using the following format:
{{
  "nodes": [
    {{"id": "0", "label": "the type of entity", "properties": {{"name": "name of entity"}}}}
  ],
  "relationships": [
    {{"type": "TYPE_OF_RELATIONSHIP", "start_node_id": "0", "end_node_id": "1", "properties": {{"details": "Description of the relationship"}}}}
  ]
}}

- Use only the information from the Input text. Do not add any additional information.
- If the input text is empty, return empty Json.
- Create meaningful relationships between entities to capture historical connections.
- An AI knowledge assistant must be able to read this graph and understand historical context.
- Multiple documents will be ingested, so make sure entity types are fairly general.

Use only the following nodes and relationships (if provided):
{schema}

Input text:
{text}
'''

neo4j_driver = neo4j.GraphDatabase.driver("neo4j url",
                                          auth=("username", "password"))

ex_llm=LLM(
   model_name="gpt-4o-mini",
   model_params={
       "response_format": {"type": "json_object"},
       "temperature": 0
   })

embedder = Embeddings()

import asyncio


kg_builder_pdf = SimpleKGPipeline(
   llm=ex_llm,
   driver=neo4j_driver,
   embedder=embedder,
   entities=node_labels,
   relations=rel_types,
   prompt_template=prompt_template,
   from_pdf=True
)

async def process_pdf():
    await kg_builder_pdf.run_async(file_path='/path to the file')

asyncio.run(process_pdf())

create_vector_index(neo4j_driver, 
                   name="text_embeddings", 
                   label="Chunk",
                   embedding_property="embedding", 
                   dimensions=1536, 
                   similarity_fn="cosine")


vector_retriever = VectorRetriever(
   neo4j_driver,
   index_name="text_embeddings",
   embedder=embedder
)


llm = LLM(model_name="gpt-4o-mini")
rag = GraphRAG(llm=llm, retriever=vector_retriever)


response = rag.search( "give a summary for this?")
print(response.answer)
