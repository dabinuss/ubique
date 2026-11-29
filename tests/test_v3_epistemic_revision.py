"""Regression contracts for revisable knowledge and informative exploration."""
from ubique.v3.storage import Journal
from ubique.v3.world_model import WorldModel
from ubique.v3.evidence import assess
from ubique.v3.experimentation import run_local_experiment
from ubique.v3.hippocampus import Hippocampus
from ubique.v3.representation import Cortex

def test_repetition_preserves_status_and_counter_evidence(tmp_path):
    world=WorldModel(Journal(tmp_path))
    original=world.claim("Memory influences learning",status="INFERRED",source_refs=["a"],confidence=.4)
    same=world.claim(original["statement"],status="CORROBORATED",source_refs=["a"],confidence=.95)
    assert same["status"]=="INFERRED" and same["confidence"]==.4
    disputed=world.claim(original["statement"],status="DISPUTED",counter_refs=["b"],confidence=.2)
    assert disputed["counter_refs"]==["b"] and disputed["status"]=="DISPUTED"
    again=world.claim(original["statement"],status="HYPOTHESIS",source_refs=["c"])
    assert again["status"]=="DISPUTED" and again["counter_refs"]==["b"]

def test_duplicate_and_unrelated_sources_do_not_inflate_independence():
    passage="Memory and attention contribute to learning in cognitive experiments."
    def ep(source, content):
        return {"source":source,"text":content,"epistemic_status":"source_passage"}
    result=assess("Memory and attention contribute to learning",[
        ep("https://example.org/a",passage),ep("https://example.org/b",passage),
        ep("https://mirror.org/a",passage),ep("https://unrelated.org/x","Volcanoes emit molten rock.")])
    assert result.independent_sources==1

def test_inconclusive_experiment_is_not_informative(tmp_path):
    journal=Journal(tmp_path/"v3")
    hip=Hippocampus(journal,legacy_path=tmp_path/"none")
    outcome=run_local_experiment({"hypothesis":"Memory affects learning"},
        {"hippocampus":hip,"cortex":Cortex(),"generation":1})
    assert outcome["performed"] and not outcome["confirmed"] and not outcome["informative"]

def test_review_keeps_textual_support_tentative(tmp_path):
    world=WorldModel(Journal(tmp_path))
    claim=world.claim("Memory and attention contribute to learning")
    result=world.review(claim["id"],[{"id":"source:a","source":"library:a",
        "text":"Memory and attention contribute to learning.",
        "epistemic_status":"source_passage"}],generation=1)
    assert result["status"]=="textual_support"
    assert world.claims[claim["id"]]["status"]=="HYPOTHESIS"
    assert world.claims[claim["id"]]["source_refs"]==["source:a"]


def test_model_generated_text_is_not_reclassified_as_source(tmp_path):
    from ubique.v3.semantics import SemanticLearner
    journal=Journal(tmp_path/"v3")
    hip=Hippocampus(journal,legacy_path=tmp_path/"none")
    world=WorldModel(journal)
    learner=SemanticLearner(journal,hip,world,Cortex())
    imagined=hip.encode("Memory and attention contribute to learning in cognitive experiments.",
                       source="library:example",epistemic_status="association_hypothesis")
    assert learner.observe(imagined,generation=1)==[]
    assert not world.claims
