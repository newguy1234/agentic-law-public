"""Regression cases for paper identity, without model or network dependencies."""
import ast
from pathlib import Path
import sys
import sqlite3
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'submission'))
from source_identity import catalogue, match_sources


def paper(source, title, **extra):
    return dict(source=source,title=title,**extra)


class IdentityTests(unittest.TestCase):
    def test_generic_overlap_does_not_name_a_paper(self):
        papers=[paper('a','Improving Stability in Training Neural Networks'),
                paper('b','Beam Control for Particle Accelerators')]
        self.assertEqual(match_sources('How can stability improve during training?',papers),set())
        self.assertEqual(match_sources('How is beam control performed?',papers),set())

    def test_ordinary_word_does_not_name_a_branded_title(self):
        papers=[paper('stable','STABLE: Gated Continual Learning for Large Language Models'),
                paper('mamba','Mamba: Linear-Time Sequence Modeling with Selective State Spaces'),
                paper('gpt','GPT-3: Language Models are Few-Shot Learners')]
        self.assertEqual(match_sources('In Dynamic Behavior of Fuzzy Cognitive Maps. Why study the covering '
                                       'for stable FCMs using the knowledge of the weights?',papers),set())
        self.assertEqual(match_sources('Stable training is hard; why?',papers),set())
        self.assertEqual(match_sources('How does STABLE gate edits?',papers),{'stable'})
        self.assertEqual(match_sources('In the paper of Mamba, why do LTI models struggle?',papers),{'mamba'})
        self.assertEqual(match_sources('how does gpt-3 learn in context?',papers),{'gpt'})

    def test_parenthesised_method_name_and_shortened_quoted_title(self):
        papers=[paper('onb','Overlap Number of Balls Model-Agnostic CounterFactuals (ONB-MACF): A Data-Morphology-based Counterfactual Generation Method'),
                paper('gpais','General Purpose Artificial Intelligence Systems (GPAIS): Properties, Definition, Taxonomy, Societal Implications and Responsible Governance'),
                paper('rag1','Harnessing Retrieval-Augmented Generation (RAGXL) for Uncovering Knowledge Gaps'),
                paper('rag2','A Survey of RAGXL Pipelines'),
                paper('llm','Large Language Models (LLM) in Practice')]
        self.assertEqual(match_sources('In ONB-MACF, is the experimental comparison unfair?',papers),{'onb'})
        self.assertEqual(match_sources('According to "General Purpose Artificial Intelligence Systems: Definition and Taxonomy", '
                                       'what would an open-world system gain?',papers),{'gpais'})
        self.assertEqual(match_sources('How does RAGXL help an LLM?',papers),set())
        self.assertEqual(match_sources('As described in "Artificial Intelligence Systems and Governance", why?',papers),set())

    def test_substrings_and_neglected_word_boundaries(self):
        papers=[paper('bert','BERT: Pre-training of Deep Bidirectional Transformers'),
                paper('albert','ALBERT: A Lite BERT for Self-supervised Learning')]
        self.assertEqual(match_sources('How does ALBERT work?',papers),{'albert'})
        self.assertEqual(match_sources('What is BERTology?',papers),set())

    def test_arxiv_exact_versioned_and_sentence_punctuation(self):
        papers=[paper('https://arxiv.org/abs/1703.03400v2','Paper one'),
                paper('https://arxiv.org/abs/1703.034001','Paper two')]
        self.assertEqual(match_sources('Explain arXiv:1703.03400.',papers),{papers[0]['source']})
        self.assertEqual(match_sources('Read 1703.03400v3',papers),{papers[0]['source']})

    def test_old_arxiv_and_url_metadata(self):
        self.assertEqual(match_sources('What does hep-th/9901001v2 find?',
            [paper('corpus:paper.pdf','A paper',url='https://arxiv.org/abs/hep-th/9901001')]),{'corpus:paper.pdf'})

    def test_quoted_and_unquoted_full_titles(self):
        papers=[paper('attention','Attention Is All You Need'),paper('other','Attention for Image Classification')]
        self.assertEqual(match_sources('In “Attention Is All You Need”, why use attention?',papers),{'attention'})
        self.assertEqual(match_sources('What does Attention Is All You Need propose?',papers),{'attention'})

    def test_hyphen_and_spacing_variants(self):
        papers=[paper('fashion','Fashion-MNIST: a Novel Image Dataset'),paper('rfcn','R-FCN: Object Detection')]
        self.assertEqual(match_sources('Can FashionMNIST train a model?',papers),{'fashion'})
        self.assertEqual(match_sources('Compare R FCN with Fashion MNIST.',papers),{'fashion','rfcn'})

    def test_ambiguous_alias_does_not_promote_multiple_papers(self):
        papers=[paper('a','BERT: Original Method'),paper('b','BERT for Image Classification')]
        self.assertEqual(match_sources('What does BERT do?',papers),set())
        self.assertEqual(match_sources('In "BERT: Original Method", what happens?',papers),{'a'})

    def test_duplicate_copies_and_empty_source(self):
        papers=[paper('a','SqueezeNet: Small Models'),paper('b','SqueezeNet: Small Models'),paper('','SqueezeNet: Small Models')]
        self.assertEqual(match_sources('How small is SqueezeNet?',papers),{'a','b'})

    def test_metadata_change_invalidates_cached_alias_index(self):
        papers=[paper('a','NetVLAD: Learnable Aggregation')]
        self.assertEqual(match_sources('Describe NetVLAD',papers),{'a'})
        papers.append(paper('b','NetVLAD for Other Tasks'))
        self.assertEqual(match_sources('Describe NetVLAD',papers),set())

    def test_generic_acronym_does_not_identify_one_paper(self):
        self.assertEqual(match_sources('How does GAN training work?',
            [paper('a','GAN Training Stability')]),set())

    def test_names_inside_a_quoted_title_do_not_promote_other_papers(self):
        papers=[paper('a','Comparing SqueezeNet and BERT for Image Classification'),
                paper('b','BERT: Original Method'),paper('c','SqueezeNet: Small Models')]
        self.assertEqual(match_sources('In "Comparing SqueezeNet and BERT for Image Classification", what is found?',papers),{'a'})
        self.assertEqual(match_sources('Compare "Comparing SqueezeNet and BERT for Image Classification" with BERT.',papers),{'a','b'})

    def test_uppercase_heading_is_not_a_method_name(self):
        self.assertEqual(match_sources('How does stability improve?',
            [paper('a','STABILITY OF PARTICLE BEAMS')]),set())

    def test_unquoted_titles_consume_nested_names_but_keep_external_mentions(self):
        papers=[paper('a','Comparing SqueezeNet and BERT for Image Classification'),
                paper('b','BERT: Original Method'),paper('c','SqueezeNet: Small Models')]
        title='Comparing SqueezeNet and BERT for Image Classification'
        self.assertEqual(match_sources('According to '+title+', what is found?',papers),{'a'})
        self.assertEqual(match_sources('Compare '+title+' with BERT.',papers),{'a','b'})

    def test_longest_title_takes_precedence_over_nested_full_title(self):
        short='A Simple Framework for Contrastive Learning'
        papers=[paper('a',short),paper('b','Revisiting '+short+' in Practice')]
        self.assertEqual(match_sources('Explain Revisiting '+short+' in Practice.',papers),{'b'})
        self.assertEqual(match_sources('Compare Revisiting '+short+' in Practice with '+short+'.',papers),{'a','b'})

    def test_named_prefix_does_not_match_derivative_models(self):
        papers=[paper('a','Mamba: Linear-Time Sequence Modeling'),
                paper('b','MambaPEFT: Efficient Fine Tuning'),paper('c','Graph-Mamba: Graph Learning')]
        self.assertEqual(match_sources('In the Mamba paper, why use selective state spaces?',papers),{'a'})

    def test_intro_alias_is_not_learned_from_a_citation_and_cache_invalidates(self):
        class DB:
            def __init__(self):
                self.conn=sqlite3.connect(':memory:')
                self.conn.execute('create table papers(id integer, source text, title text)')
                self.conn.execute('create table chunks(paper_id integer,kind text,position integer,text_z blob)')
            def list_papers(self):
                return [dict(id=r[0],source=r[1],title=r[2]) for r in self.conn.execute('select * from papers')]
        db=DB()
        self.addCleanup(db.conn.close)
        db.conn.executemany('insert into papers values(?,?,?)',[(1,'a','A Simple Framework for Contrastive Learning'),(2,'b','A Survey of Contrastive Learning')])
        for pid,text in [(1,'This paper presents SimCLR: a simple framework.'),(2,'We compare SimCLR with other methods.')]:
            db.conn.execute('insert into chunks values(?,?,?,?)',(pid,'text',0,zlib.compress(text.encode())))
        self.assertEqual(match_sources('In SimCLR, what changes?',catalogue(db)),{'a'})
        db.conn.execute('update chunks set text_z=? where paper_id=1',(zlib.compress(b'No self introduction here.'),))
        self.assertEqual(match_sources('In SimCLR, what changes?',catalogue(db)),set())

    def test_named_probe_filters_ids_and_checks_both_catalogues(self):
        source=(ROOT/'submission/main.py').read_text(encoding='utf-8')
        nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)
               and n.name in ('_matched_sources','_identity_restricted_hits')]
        scope={'_search_named':lambda db,queries,ids,k:ids}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'identity_helpers','exec'),scope)
        class DB:
            def __init__(self,rows): self.rows=rows
            def list_papers(self): return self.rows
        a=DB([paper('a','BERT: Original Method',id=1)])
        b=DB([paper('b','BERT for Other Tasks',id=2)])
        self.assertEqual(scope['_matched_sources']('BERT',a,b),set())
        self.assertEqual(scope['_identity_restricted_hits']('irrelevant',a,['q'],60,{'a'}),[1])
        self.assertEqual(scope['_identity_restricted_hits']('irrelevant',b,['q'],60,{'a'}),[])

    def test_v60_and_packaging_include_same_matcher(self):
        self.assertEqual((ROOT/'submission/source_identity.py').read_text(encoding='utf-8'),
                         (ROOT/'submission_v60/source_identity.py').read_text(encoding='utf-8'))
        self.assertIn('"source_identity.py"',(ROOT/'make_submission.py').read_text())

    def test_named_supplied_paper_is_retrieved_and_deduplicated_before_reranking(self):
        source=(ROOT/'submission/main.py').read_text(encoding='utf-8')
        nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)
               and n.name in ('_matched_sources','_identity_restricted_hits','_select_context_hits')]
        class DB:
            def __init__(self,rows): self.rows=rows
            def list_papers(self): return self.rows
        corpus=DB([paper('corpus:bert','BERT: Original Method',id=1)])
        knowledge=DB([])
        target=dict(id=8,source='corpus:bert',text='The requested method.',score=0.8)
        distractor=dict(id=8,source='corpus:other',text='Other evidence.',score=0.9)
        reranked=[]
        def rerank(q,hits,**kwargs):
            reranked.extend(hits)
            return hits
        scope=dict(MULTI_INTENT=False,TABLE_PROBE_K=0,IDENTITY_MATCH=True,RERANK=True,
                   RERANK_FUSION=False,DEVICE='cpu',ARXIV_K=0,RETRIEVAL_CANDIDATES=60,
                   MAX_CONTEXT_PAPERS=24,MIN_ARXIV_SCORE=0.3,MAX_CONTEXT_TOKENS=1000,
                   RETRIEVAL_CONTEXT_TOKENS=1000,NEIGHBOR_DEPTH=0,
                   qtype_boost=lambda q:(),rerank=rerank,
                   _multiquery_hits=lambda db,*args:[distractor] if db is corpus else [],
                   _search_named=lambda db,*args:[target,target])
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'selection','exec'),scope)
        class Toolbox:
            def expand_query(self,q): return q
        selected=scope['_select_context_hits']('Explain BERT','unused',
            lambda text,**kw:dict(input_ids=text.split()),corpus,knowledge,Toolbox())
        self.assertEqual(selected,[target,distractor])
        self.assertEqual(len(reranked),2)


if __name__=='__main__':
    unittest.main()
