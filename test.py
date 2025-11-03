import google.generativeai as genai
genai.configure(api_key="AIzaSyB6LAkCFHLi3Bsyx-S8Xse1V4gvaEF3sRg")

for m in genai.list_models():
    print(m.name)
