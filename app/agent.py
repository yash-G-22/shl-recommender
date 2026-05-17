"""
Core agent logic for the SHL Assessment Recommendation Agent.

Orchestrates the full pipeline:
1. Extract user query from conversation history
2. Run semantic retrieval over the catalog
3. Build the LLM prompt with retrieval context
4. Call Groq API for response generation
5. Parse and validate the structured response
6. Post-validate recommendations against the catalog
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional

from groq import Groq

from app.catalog import SHLCatalog
from app.prompts import USER_TURN_TEMPLATE, build_system_prompt
from app.retriever import CatalogRetriever
from app.schemas import ChatResponse, Recommendation

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_TEMPERATURE = 0.3  
DEFAULT_MAX_TOKENS = 2048


class SHLAgent:

    def __init__(
        self,
        catalog: SHLCatalog,
        retriever: CatalogRetriever,
        groq_api_key: str,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ):
        self.catalog = catalog
        self.retriever = retriever
        self.client = Groq(api_key=groq_api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def process_chat(self, messages: list[dict]) -> ChatResponse:
        try:
            # Step 1: Build retrieval query from conversation context
            retrieval_query = self._build_retrieval_query(messages)
            logger.info("Retrieval query: %s", retrieval_query[:200])

            # Step 2: Retrieve relevant assessments
            catalog_context = self.retriever.get_context_for_query(
                retrieval_query, top_k=20
            )

            # Step 3: Build the system prompt with catalog context
            system_prompt = build_system_prompt(catalog_context)

            # Step 4: Call the LLM
            llm_response = self._call_llm(system_prompt, messages)
            logger.info("LLM response length: %d chars", len(llm_response))

            # Step 5: Parse the structured response
            parsed = self._parse_response(llm_response)

            # Step 6: Validate recommendations against catalog
            validated = self._validate_recommendations(parsed)

            return validated

        except Exception as e:
            logger.error("Agent error: %s", e, exc_info=True)
            return ChatResponse(
                reply="I apologize, but I encountered an issue processing your request. Could you please rephrase your question about SHL assessments?",
                recommendations=[],
                end_of_conversation=False,
            )

    def _build_retrieval_query(self, messages: list[dict]) -> str:
        
        user_messages = [m["content"] for m in messages if m["role"] == "user"]

        if not user_messages:
            return ""

        # Use the last 3 user messages for context-aware retrieval
        recent_user_msgs = user_messages[-3:]
        query = " ".join(recent_user_msgs)

        assistant_messages = [m["content"] for m in messages if m["role"] == "assistant"]
        if assistant_messages:
            last_assistant = assistant_messages[-1]
            if len(user_messages[-1].split()) < 15:  # Short follow-up
                query = f"{query} {last_assistant[:500]}"

        return query

    def _call_llm(self, system_prompt: str, messages: list[dict]) -> str:
       
        # Build the messages array for the API call
        api_messages = [{"role": "system", "content": system_prompt}]

        # Add conversation history
        for msg in messages:
            api_messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })

        api_messages.append({
            "role": "user",
            "content": USER_TURN_TEMPLATE,
        })

        response = self.client.chat.completions.create(
            model=self.model,
            messages=api_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
        )

        return response.choices[0].message.content

    def _parse_response(self, raw_response: str) -> ChatResponse:

        cleaned = raw_response.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.warning("Failed to parse LLM JSON response: %s", e)
            # Try to extract JSON from the response
            json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if json_match:
                try:
                    data = json.loads(json_match.group())
                except json.JSONDecodeError:
                    return ChatResponse(
                        reply=cleaned if cleaned else "I apologize for the confusion. Could you please tell me more about the role you're hiring for?",
                        recommendations=[],
                        end_of_conversation=False,
                    )
            else:
                return ChatResponse(
                    reply=cleaned if cleaned else "Could you please tell me more about what you're looking for?",
                    recommendations=[],
                    end_of_conversation=False,
                )

        reply = data.get("reply", "")
        recommendations_raw = data.get("recommendations", [])
        end_of_conversation = bool(data.get("end_of_conversation", False))

        recommendations = []
        for rec in recommendations_raw:
            if isinstance(rec, dict) and "name" in rec and "url" in rec:
                recommendations.append(
                    Recommendation(
                        name=rec["name"],
                        url=rec["url"],
                        test_type=rec.get("test_type", "K"),
                    )
                )

        return ChatResponse(
            reply=reply,
            recommendations=recommendations,
            end_of_conversation=end_of_conversation,
        )

    def _validate_recommendations(self, response: ChatResponse) -> ChatResponse:
        if not response.recommendations:
            return response

        validated_recs = []
        for rec in response.recommendations:
            # Try to find the assessment in the catalog
            match = self.catalog.validate_recommendation(rec.name, rec.url)

            if match:
                # Use the canonical name and URL from the catalog
                validated_recs.append(
                    Recommendation(
                        name=match.name,
                        url=match.url,
                        test_type=match.test_type,
                    )
                )
            else:
                # Try fuzzy match as a last resort
                fuzzy = self.catalog.fuzzy_search_by_name(rec.name, threshold=0.5)
                if fuzzy:
                    logger.info(
                        "Fuzzy-matched '%s' → '%s'", rec.name, fuzzy.name
                    )
                    validated_recs.append(
                        Recommendation(
                            name=fuzzy.name,
                            url=fuzzy.url,
                            test_type=fuzzy.test_type,
                        )
                    )
                else:
                    logger.warning(
                        "Dropping hallucinated recommendation: %s (%s)",
                        rec.name,
                        rec.url,
                    )

        # Deduplicate by URL
        seen_urls = set()
        unique_recs = []
        for rec in validated_recs:
            if rec.url.lower() not in seen_urls:
                seen_urls.add(rec.url.lower())
                unique_recs.append(rec)

        # Cap at 10
        unique_recs = unique_recs[:10]

        # If all recommendations were dropped, update the reply
        if not unique_recs and response.recommendations:
            logger.warning("All recommendations were invalidated")
            return ChatResponse(
                reply=response.reply + "\n\nI'd like to refine my suggestions. Could you provide more details about the specific skills or role you're assessing for?",
                recommendations=[],
                end_of_conversation=False,
            )

        return ChatResponse(
            reply=response.reply,
            recommendations=unique_recs,
            end_of_conversation=response.end_of_conversation,
        )
