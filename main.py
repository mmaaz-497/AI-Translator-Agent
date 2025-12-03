import streamlit as st
import asyncio
import traceback

from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    RunResult,
    Runner,
    ToolCallOutputItem,
    set_tracing_disabled,
)
from model_config import config, external_client

set_tracing_disabled(disabled=True)

# ----------------------------
# Robust extractor (tries several fallbacks)
# ----------------------------
async def extract_json_payload(run_result: RunResult) -> str:
    """
    Try several strategies to get a useful textual payload:
    1. Last ToolCallOutputItem.output (plain text)
    2. Any ToolCallOutputItem.output (first found)
    3. run_result.final_output if available
    4. join of all new_items outputs
    5. empty string fallback
    """
    try:
        # 1. Check last ToolCallOutputItem
        for item in reversed(getattr(run_result, "new_items", []) or []):
            if isinstance(item, ToolCallOutputItem) and getattr(item, "output", None):
                return item.output.strip()

        # 2. Any ToolCallOutputItem
        for item in getattr(run_result, "new_items", []) or []:
            if isinstance(item, ToolCallOutputItem) and getattr(item, "output", None):
                return item.output.strip()

        # 3. final_output attribute (some SDK versions)
        if hasattr(run_result, "final_output") and getattr(run_result, "final_output"):
            return str(run_result.final_output).strip()

        # 4. Try building from new_items (generic)
        built = []
        for item in getattr(run_result, "new_items", []) or []:
            try:
                # Often items have `.output` or `.text`
                if hasattr(item, "output") and item.output:
                    built.append(str(item.output).strip())
                elif hasattr(item, "text") and item.text:
                    built.append(str(item.text).strip())
                else:
                    # stringify the object minimally
                    built.append(repr(item))
            except Exception:
                continue

        if built:
            return "\n".join(built).strip()

        # 5. Fallback empty
        return ""

    except Exception as e:
        # If extractor itself fails, return a clear error marker
        return f"EXTRACTOR ERROR: {str(e)}"

# ----------------------------
# Initialize Agents (unchanged semantics)
# ----------------------------
@st.cache_resource
def initialize_agents():
    english_agent = Agent(
        name="english agent",
        instructions="Translate the user input to English. Return ONLY the translated text.",
        model=OpenAIChatCompletionsModel(model="gemini-2.5-flash", openai_client=external_client),
    )

    urdu_agent = Agent(
        name="urdu agent",
        instructions="Translate the user input to Urdu. Return ONLY the translated text.",
        model=OpenAIChatCompletionsModel(model="gemini-2.5-flash", openai_client=external_client),
    )

    roman_urdu_agent = Agent(
        name="roman urdu agent",
        instructions="Translate the user input to Roman Urdu (Urdu written in English letters). Return ONLY the translated text.",
        model=OpenAIChatCompletionsModel(model="gemini-2.5-flash", openai_client=external_client),
    )

    orchestrator_agent = Agent(
        name="orchestrator agent",
        instructions=(
            "You are a translation router. Based on the user's request, call exactly ONE tool. "
            "Do NOT translate directly. ALWAYS use a tool. "
            "Return ONLY the tool output (no JSON wrapper)."
        ),
        tools=[
            english_agent.as_tool(
                tool_name="translate_to_english",
                tool_description="Translate the user's message to English",
                custom_output_extractor=extract_json_payload,
            ),
            urdu_agent.as_tool(
                tool_name="translate_to_urdu",
                tool_description="Translate the user's message to Urdu",
                custom_output_extractor=extract_json_payload,
            ),
            roman_urdu_agent.as_tool(
                tool_name="translate_to_roman_urdu",
                tool_description="Translate the user's message to Roman Urdu",
                custom_output_extractor=extract_json_payload,
            ),
        ],
    )

    return orchestrator_agent

# ----------------------------
# Runner wrapper (returns rich debug info)
# ----------------------------
async def translate_text(agent, text, max_turns=5):
    """
    Runs the Runner and returns a dictionary with:
      - success: bool
      - translated_text: str (best-effort)
      - debug: raw RunResult (repr or dict) for debugging
      - error: optional error string
    """
    try:
        run_result = await Runner.run(
            agent,
            text,
            run_config=config,
            max_turns=max_turns,
        )

        # Try to extract text using our extractor (call it synchronously via asyncio)
        try:
            # If extractor is async, await it
            extracted = await extract_json_payload(run_result)
        except Exception:
            # Fallback to simple attribute read
            extracted = getattr(run_result, "final_output", "") or ""

        # Build a debug snapshot (do not assume JSON-serializable)
        debug_snapshot = {}
        try:
            # Common fields
            debug_snapshot["final_output"] = getattr(run_result, "final_output", None)
            debug_snapshot["new_items_repr"] = [repr(i) for i in getattr(run_result, "new_items", []) or []]
            # Try to get a dict of item outputs if present
            item_outputs = []
            for i in getattr(run_result, "new_items", []) or []:
                try:
                    o = {}
                    if hasattr(i, "output"):
                        o["output"] = i.output
                    if hasattr(i, "name"):
                        o["name"] = getattr(i, "name")
                    if hasattr(i, "__class__"):
                        o["type"] = i.__class__.__name__
                    item_outputs.append(o)
                except Exception:
                    item_outputs.append({"repr": repr(i)})
            debug_snapshot["items"] = item_outputs
        except Exception as e:
            debug_snapshot["debug_build_error"] = str(e)

        return {
            "success": True,
            "translated_text": extracted or "",
            "debug": debug_snapshot,
            "raw_run_result_repr": repr(run_result),
            "error": None,
        }

    except Exception as e:
        tb = traceback.format_exc()
        return {
            "success": False,
            "translated_text": "",
            "debug": {"exception": str(e), "traceback": tb},
            "raw_run_result_repr": None,
            "error": str(e),
        }

# ----------------------------
# Streamlit UI
# ----------------------------
def main():
    st.set_page_config(
        page_title="AI Translation Assistant - Muhammad Maaz",
        page_icon="🌐",
        layout="wide",
    )

    st.title("🌐 AI Translation Assistant")
    st.markdown("**By Muhammad Maaz**")
    st.markdown("Translate text between English and Urdu using AI agents")

    with st.spinner("Initializing AI agents..."):
        agent = initialize_agents()

    st.sidebar.header("Settings")
    max_turns = st.sidebar.slider("Max Translation Turns", 1, 10, 5)
    show_debug = st.sidebar.checkbox("Show debug output (for troubleshooting)", value=False)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📝 Input Text")
        input_text = st.text_area("Enter text to translate:", placeholder="Type your text here...", height=200)

        translation_type = st.radio(
            "Translation Direction:",
            ["Auto-detect", "To English", "To Urdu", "To Roman Urdu"],
            help="Choose translation direction or let the AI auto-detect",
        )

        if st.button("🚀 Translate", type="primary", use_container_width=True):
            if not input_text.strip():
                st.error("Please enter some text to translate.")
            else:
                with st.spinner("Translating..."):
                    if translation_type == "To English":
                        prompt = f"Translate this to English: {input_text}"
                    elif translation_type == "To Urdu":
                        prompt = f"Translate this to Urdu: {input_text}"
                    elif translation_type == "To Roman Urdu":
                        prompt = f"Translate this to Roman Urdu: {input_text}"
                    else:
                        # Auto-detect: ask orchestrator to decide which tool to call
                        prompt = input_text

                    # Run the translation (safely)
                    result = asyncio.run(translate_text(agent, prompt, max_turns))

                    # Save to session state
                    st.session_state.translation_result = result.get("translated_text", "")
                    st.session_state.translation_debug = result

    with col2:
        st.subheader("🎯 Translation Result")
        if hasattr(st.session_state, "translation_result") and st.session_state.translation_result:
            st.success("Translation completed!")
            st.text_area("Translated text:", value=st.session_state.translation_result, height=200, disabled=True)

            if st.button("📋 Copy Result", use_container_width=True):
                st.write("Result copied to clipboard!")
                st.code(st.session_state.translation_result)
        else:
            st.info("Enter text and click 'Translate' to see results here.")

        # Debug output
        if show_debug and hasattr(st.session_state, "translation_debug"):
            st.markdown("---")
            st.subheader("🔍 Debug output")
            debug = st.session_state.translation_debug
            try:
                st.json(debug.get("debug", {}))
            except Exception:
                st.write("Debug (raw):")
                st.write(debug)

            st.markdown("**Raw RunResult repr**")
            st.code(debug.get("raw_run_result_repr", "None"))

            if debug.get("error"):
                st.error(f"Runner error: {debug['error']}")

    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            <p>Developed by <strong>Muhammad Maaz</strong></p>
            <p>Powered by OpenAI Agents SDK • Built with Streamlit</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
