from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from rag_service import ask_medical_assistant

from guardrails import (
    check_input_guardrails,
    check_output_guardrails
)

from hitl import (
    create_approval_request,
    get_approval_request,
    approve_request,
    reject_request
)


# ---------------------------------------------------------
# FastAPI
# ---------------------------------------------------------

app = FastAPI(
    title="Medical AI Assistant API",
    description=(
        "Medical Agentic RAG with "
        "Guardrails and Human-in-the-Loop"
    ),
    version="2.0.0"
)


# ---------------------------------------------------------
# Request model
# ---------------------------------------------------------

class QuestionRequest(BaseModel):

    question: str


class ApprovalRequest(BaseModel):

    approval_id: str


# ---------------------------------------------------------
# Root
# ---------------------------------------------------------

@app.get("/")
def root():

    return {

        "status": "running",

        "message": (
            "Medical AI Assistant "
            "with Guardrails and HITL"
        )

    }


# ---------------------------------------------------------
# Health
# ---------------------------------------------------------

@app.get("/health")
def health():

    return {

        "status": "healthy"

    }


# =========================================================
# ASK
# =========================================================

@app.post("/ask")
def ask_question(
    request: QuestionRequest
):

    question = request.question.strip()


    # -----------------------------------------------------
    # INPUT GUARDRAIL
    # -----------------------------------------------------

    guardrail = check_input_guardrails(
        question
    )


    # -----------------------------------------------------
    # BLOCK
    # -----------------------------------------------------

    if not guardrail.allowed:

        return {

            "status": "BLOCKED",

            "answer": (
                "I cannot process this request."
            ),

            "reason": guardrail.reason,

            "sources": []

        }


    # -----------------------------------------------------
    # HUMAN-IN-THE-LOOP
    # -----------------------------------------------------

    if guardrail.requires_human:

        approval = create_approval_request(

            question=question,

            reason=guardrail.reason

        )


        return {

            "status": "HUMAN_REVIEW",

            "approval_id": (
                approval["approval_id"]
            ),

            "answer": (
                "This request requires "
                "human review before processing."
            ),

            "reason": guardrail.reason,

            "sources": []

        }


    # -----------------------------------------------------
    # NORMAL RAG
    # -----------------------------------------------------

    try:

        result = ask_medical_assistant(
            question
        )


        answer = result.get(
            "answer",
            ""
        )


        # -------------------------------------------------
        # OUTPUT GUARDRAIL
        # -------------------------------------------------

        output_guardrail = (
            check_output_guardrails(answer)
        )


        if not output_guardrail.allowed:

            return {

                "status": "OUTPUT_BLOCKED",

                "answer": (
                    "The generated response "
                    "could not pass the safety check."
                ),

                "reason": (
                    output_guardrail.reason
                ),

                "sources": []

            }


        return {

            "status": "COMPLETED",

            "answer": answer,

            "sources": result.get(
                "sources",
                []
            )

        }


    except Exception as error:

        print(
            "RAG ERROR:",
            error
        )

        raise HTTPException(

            status_code=500,

            detail=str(error)

        )


# =========================================================
# HUMAN APPROVAL
# =========================================================

@app.get("/approval/{approval_id}")
def get_approval(
    approval_id: str
):

    request = get_approval_request(
        approval_id
    )


    if not request:

        raise HTTPException(

            status_code=404,

            detail="Approval request not found."

        )


    return request


# =========================================================
# APPROVE
# =========================================================

@app.post("/approval/approve")
def approve(
    request: ApprovalRequest
):

    approval = approve_request(
        request.approval_id
    )


    if not approval:

        raise HTTPException(

            status_code=404,

            detail="Approval request not found."

        )


    # -----------------------------------------------------
    # IMPORTANT
    #
    # Human approved the request.
    # We can now execute the controlled operation.
    #
    # For this POC we use the medical-document RAG.
    # We do NOT automatically prescribe medication.
    # -----------------------------------------------------

    try:

        result = ask_medical_assistant(

            approval["question"]

        )


        answer = result.get(
            "answer",
            ""
        )


        output_guardrail = (
            check_output_guardrails(answer)
        )


        if not output_guardrail.allowed:

            return {

                "status": "OUTPUT_BLOCKED",

                "answer": (
                    "The response failed "
                    "the output safety check."
                ),

                "reason": (
                    output_guardrail.reason
                ),

                "sources": []

            }


        return {

            "status": "APPROVED_AND_COMPLETED",

            "answer": answer,

            "sources": result.get(
                "sources",
                []
            )

        }


    except Exception as error:

        raise HTTPException(

            status_code=500,

            detail=str(error)

        )


# =========================================================
# REJECT
# =========================================================

@app.post("/approval/reject")
def reject(
    request: ApprovalRequest
):

    approval = reject_request(
        request.approval_id
    )


    if not approval:

        raise HTTPException(

            status_code=404,

            detail="Approval request not found."

        )


    return {

        "status": "REJECTED",

        "answer": (
            "The request was not approved "
            "for processing."
        )

    }