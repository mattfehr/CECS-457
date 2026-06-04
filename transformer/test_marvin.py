import os
from dotenv import load_dotenv
import marvin
from marvin import Task
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
import httpx
from typing import List

load_dotenv()

# # simple task
# print(marvin.run("Write a haiku about Python programming"))

# # with a specific result type
# numbers = marvin.run(
#     "Generate 100 random numbers between 1 and 10",
#     result_type = list[int]
# )
# print(numbers)
# plt.hist(numbers)
# plt.show()

# class Delivery(BaseModel):
#     timestamp: datetime
#     dimensions: tuple[int, int]

# def check_weather(location: str) -> str:
#     url = f"https://wttr.in/{location}?format=%C+%t"
#     return httpx.get(url).text

# # Define a structure output type
# class WeatherForecast(BaseModel):
#     temperature: float
#     conditions: str
#     precipitation_chance: float | str = "unknown"

# task = Task(
#     instructions = "Get the weather of San Francisco",
#     result_type = WeatherForecast,
#     tools = [check_weather] # custom tools
# )

# # run the task
# forecast = task.run()
# print(forecast)

### Ask user to enter a chunk of text
### Define Output Structure to be an array of 5 of type string (limit the options to emojis)
### Orchestrate the marvin agent to summarize the input text, return type as list of emojis
### Print an example

user_input = str(input("Enter a chunk of texT: "))

class EmojiSummary(BaseModel):
    emojis: List[str] = Field(..., min_length=5, max_length=5, description="A list of emojis representing the sentiment")

task = Task(
    instructions = f"Given this chunk of text: '{user_input}' I want you to summarize the text using 5 emojis return in a list",
    result_type = EmojiSummary,
    tools=None
)

emojis = task.run()
print(emojis)

