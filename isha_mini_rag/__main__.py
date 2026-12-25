from .rag import MiniRAG
def main():
    rag=MiniRAG().add_many([
      {"id":"1","title":"Raft","text":"Raft is a consensus algorithm. Raft elects a leader to replicate logs."},
      {"id":"2","title":"TF-IDF","text":"TF-IDF weights rare terms higher. It is used for document retrieval."},
      {"id":"3","title":"Python","text":"Python is a programming language known for readability."}])
    for q in ["How does Raft replicate logs?","What is TF-IDF used for?"]:
        print(q); print(rag.answer(q))
if __name__=="__main__": main()
