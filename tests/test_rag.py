import unittest
from isha_mini_rag import MiniRAG
class T(unittest.TestCase):
    def setUp(self):
        self.rag=MiniRAG().add_many([
          {"id":"1","title":"Raft","text":"Raft elects a leader. The leader replicates logs to followers."},
          {"id":"2","title":"Cats","text":"Cats sleep for long hours every day."}])
    def test_search_ranks_relevant_first(self):
        hits=self.rag.search("leader replicates logs"); self.assertEqual(hits[0][0].id,"1")
    def test_answer_extracts_sentence(self):
        a=self.rag.answer("Who replicates logs?"); self.assertIn("replicates",a["answer"])
    def test_sources_present(self):
        self.assertTrue(self.rag.answer("leader")["sources"])
    def test_no_match(self):
        self.assertEqual(self.rag.search("quantum zebra xyz"),[])
    def test_empty_index(self):
        self.assertEqual(MiniRAG().answer("hi")["sources"],[])
    def test_add_single(self):
        r=MiniRAG().add("x","hello world"); self.assertEqual(r.search("hello")[0][0].id,"x")
if __name__=="__main__": unittest.main()
