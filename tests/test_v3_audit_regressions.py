"""Regression tests for epistemic revision and archival retrieval."""
from ubique.v3.storage import Journal
from ubique.v3.world_model import WorldModel
from ubique.v3.evidence import explicit_support
from ubique.v3.experimentation import run_local_experiment
from ubique.v3.hippocampus import Hippocampus
from ubique.v3.representation import Cortex

CLAIM = "Memory and attention contribute to learning."

def source(identifier, family, text):
    return {"id":identifier,"source":family,"text":text,"epistemic_status":"source_passage"}

def test_textual_corroboration_requires_distinct_nonduplicate_sources(tmp_path):
    a=source("a","library:a",CLAIM)
    copy=source("b","library:b",CLAIM)
    b=source("c","library:c",CLAIM+" Different methods are discussed.")
    assert len(explicit_support(CLAIM,[a,copy]))==1
    assert len(explicit_support(CLAIM,[a,b]))==2
    assert not explicit_support(CLAIM,[source("d","library:d","Learning and attention contribute to memory.")])
    world=WorldModel(Journal(tmp_path))
    claim=world.claim(CLAIM,source_refs=["a","c"])
    result=world.review(claim["id"],[a,b])
    assert result["revised"]
    assert world.claims[claim["id"]]["status"]=="CORROBORATED"
    assert world.claims[claim["id"]]["corroboration_scope"]=="explicit_textual_agreement"
    assert world.claims[claim["id"]]["confidence"]==claim["confidence"]
    conflict=source("e","library:e","Memory and attention do not contribute to learning.")
    world.review(claim["id"],[conflict])
    assert world.claims[claim["id"]]["status"]=="DISPUTED"

def test_experiment_recovers_old_sources_and_does_not_count_repeat(tmp_path):
    journal=Journal(tmp_path/"v3")
    hip=Hippocampus(journal,legacy_path=tmp_path/"none")
    world=WorldModel(journal)
    a=hip.encode(CLAIM,source="library:a",epistemic_status="source_passage")
    for n in range(125):
        hip.encode("Volcanoes emit molten rock.",source="library:unrelated",epistemic_status="source_passage")
    claim=world.claim(CLAIM)
    ctx={"hippocampus":hip,"world":world,"cortex":Cortex(),"generation":1}
    spec={"experiment_type":"review_claim","claim_id":claim["id"],"hypothesis":CLAIM}
    first=run_local_experiment(spec,ctx)
    second=run_local_experiment(spec,ctx)
    assert a["id"] in first["evidence_ids"]
    assert first["informative"] and not first["confirmed"]
    assert second["performed"] and not second["informative"]
