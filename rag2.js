import "cheerio";
import { CheerioWebBaseLoader } from "@langchain/community/document_loaders/web/cheerio";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import "dotenv/config";
import { AlibabaTongyiEmbeddings } from "@langchain/community/embeddings/alibaba_tongyi";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { ChatDeepSeek } from "@langchain/deepseek";
import { Annotation } from "@langchain/langgraph";
import { pull } from 'langchain/hub'
import { StateGraph } from '@langchain/langgraph'

const llm = new ChatDeepSeek({
    model: "deepseek-chat",
    temperature: 0,
    // other params...
});

// Load and chunk contents of blog
const pTagSelector = "p";
const cheerioLoader = new CheerioWebBaseLoader(
    "https://www.wangeditor.com/v5/development.html",
    {
        selector: pTagSelector,
    }
);
const docs = await cheerioLoader.load();

const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
});
const allSplits = await splitter.splitDocuments(docs);

const embeddings = new AlibabaTongyiEmbeddings({});
const vectorStore = new MemoryVectorStore(embeddings);
await vectorStore.addDocuments(allSplits);

const StateAnnotation = Annotation.Root({
    question: Annotation, // 用户输入的问题
    context: Annotation, // 从 vectorStore 中检索出来的结果
    answer: Annotation, // 最终输入给用户的结果
});

const retrieve = async (state) => {
    console.log("retrieve... question: ", state.question);
    const retrievedDocs = await vectorStore.similaritySearch(state.question);
    return { context: retrievedDocs };
};

const promptTemplate = await pull('rlm/rag-prompt')

const generate = async (state) => {
    console.log('generate... context: ', state.context.length)
    const docsContent = state.context.map((doc) => doc.pageContent).join('\n')
    const messages = await promptTemplate.invoke({
        question: state.question,
        context: docsContent,
    })
    const response = await llm.invoke(messages)
    return { answer: response.content }
}

const graph = new StateGraph(StateAnnotation)
  .addNode('retrieve', retrieve)
  .addNode('generate', generate)
  .addEdge('__start__', 'retrieve')
  .addEdge('retrieve', 'generate')
  .addEdge('generate', '__end__')
  .compile()

  let inputs = { question: '什么是 ModalMenu?' }
  const result = await graph.invoke(inputs)
  console.log('res ', result.answer)

//   const stream = await graph.stream(inputs, { streamMode: 'messages' })
//   for await (const [message, _metadata] of stream) {
//     process.stdout.write(message.content + '|')
//   }
