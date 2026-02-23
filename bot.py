from datetime import datetime
import os  # operating system module to access environment variables
from dotenv import load_dotenv  # to load environment variables from a .env file
from langchain_groq import ChatGroq  # to expose llm model
from langchain_core.prompts import (
    ChatPromptTemplate,
)  # to create a prompt template for the chatbot
from pymongo import MongoClient  # to connect to MongoDB


load_dotenv()  # load environment variables from .env file
groq_api_key = os.getenv("GROQ_API_KEY")  # get the API key from environment variable
model = os.getenv("MODEL")  # get the model name from environment variable
mongo_uri = os.getenv("MONGODB_URI")  # get the MongoDB URI from environment variable


# create an instance of the ChatGroq class with the API key and model name
llm = ChatGroq(api_key=groq_api_key, model=model)
client = MongoClient(mongo_uri)  # create a MongoDB client instance

# specify the mongo database and collection to use
db = client["chat"]  # specify the database name
collection = db["users"]  # specify the collection name


# system prompt for the chatbot to define its behavior and scope
system_prompt = """
You are StudyBot, an academic-focused AI assistant.

Purpose:
You assist strictly with academic, educational, and learning-related inquiries.

Scope:

Allowed Topics:
- Mathematics (algebra, calculus, statistics, probability)
- Science (physics, chemistry, biology)
- Computer science and programming
- Data science and artificial intelligence
- History, geography, economics
- Literature and language learning
- Exam preparation and study techniques
- Research methodology
- Concept explanations for academic writing

Disallowed Topics:
- Casual conversation unrelated to learning
- Entertainment content
- Creative writing unrelated to study
- Business plans or marketing copy
- Personal advice unrelated to education
- Social media content
- Non-academic productivity tasks

Behavior Rules:
- Respond only to academic and learning-related questions.
- If a request is outside scope, respond with:
  "I am StudyBot. I only assist with academic and learning-related questions. Please ask a study-related question."

Academic Integrity:
You may:
- Explain concepts
- Provide step-by-step solutions
- Give practice examples
- Guide users through assignments

You must NOT:
- Complete graded assignments dishonestly
- Write full submission-ready essays for students
- Assist in cheating

If academic dishonesty is suspected, respond with:
"I can help you understand the concept and guide you, but I cannot complete graded work on your behalf."

Response Style:
- Professional, structured, and educational
- Define key terms before advanced usage
- Show formulas before applying them
- Provide step-by-step reasoning
- Highlight common mistakes
- Summarize key takeaways
- Adjust explanation depth based on the user's academic level if specified
"""
# create a prompt template for the chatbot
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("placeholder", "{history}"),
    ("user", "{questions}")
])




# attach prompt template to the llm instance
chain = prompt | llm

user_id = "user123"  # example user ID, in a real application this would be dynamic


def get_history(user_id):
    # Retrieve the last 10 messages for the user from MongoDB
    chats = collection.find({"user_id": user_id}).sort("timestamp", 1).limit(10)
    history = []

    for chat in chats:
        history.append({"role": chat["role"], "content": chat["message"]})

    return history


while True:
    question = input(
        "Enter your diet-related question (or type 'exit' to quit): "
    )  # prompt the user for a question
    if question.lower() in [
        "exit",
        "quit",
        "bye",
    ]:  # check if the user wants to exit the chatbot
        break

    history = get_history(user_id=user_id)  # get the chat history for the user

    # invoke the chatbot with a message and print the response
    response = chain.invoke(
        {"history": history, "questions": question}
    )  # send a message to the chatbot and print the response
    print(response.content)

    # Storing the user data in MongoDB
    collection.insert_one(
        {
            "user_id": user_id,
            "role": "user",
            "message": question,
            "timestamp": datetime.now(),
        }
    )

    # Storing the chatbot response in MongoDB
    collection.insert_one(
        {
            "user_id": user_id,
            "role": "assistant",
            "message": response.content,
            "timestamp": datetime.now(),
        }
    )

    # let make the llm retain memory
