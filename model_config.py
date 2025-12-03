from agents import OpenAIChatCompletionsModel, AsyncOpenAI, RunConfig

from dotenv import find_dotenv,get_key



gemini_api_key = get_key(find_dotenv(),"GEMINI_API_KEY")


external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client= external_client,

)

config = RunConfig(
    model=model,
    tracing_disabled=True, 
)