import { TextLoader } from 'langchain/document_loaders/fs/text'
import { ChatDeepSeek } from '@langchain/deepseek'
import 'dotenv/config'
import { createStuffDocumentsChain } from 'langchain/chains/combine_documents'
import { StringOutputParser } from '@langchain/core/output_parsers'
import { PromptTemplate, ChatPromptTemplate } from '@langchain/core/prompts'
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters'
import { Send } from '@langchain/langgraph'
import { Document } from '@langchain/core/documents'
import { collapseDocs, splitListOfDocs } from 'langchain/chains/combine_documents/reduce'
import { StateGraph, Annotation } from '@langchain/langgraph'

// 加载本地文档，模拟从数据库获取文档内容
async function loadMarkdownWithLoader(filePath) {
    const loader = new TextLoader(filePath)
    return await loader.load()
}

const doc = await loadMarkdownWithLoader('data/blog1.md')
// console.log(
//     'doc content',
//     doc[0].pageContent.length,
//     doc[0].pageContent.substring(0, 300)
// )

const llm = new ChatDeepSeek({
    model: 'deepseek-chat',
    temperature: 0,
})

// Define prompt
const prompt = PromptTemplate.fromTemplate(
    `简单总结这篇文章，200 字以内。
    
    <article>
    {context}
    </article>
    `
)

// Instantiate
const chain = await createStuffDocumentsChain({
    llm: llm,
    outputParser: new StringOutputParser(),
    prompt,
})

// Invoke
const result = await chain.invoke({ context: doc })
// console.log('result...', result)

const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 100,
})

const splitDocs = await textSplitter.splitDocuments(doc)
console.log(`Generated ${splitDocs.length} documents.`)

// 查看拆分结果
// splitDocs.forEach((doc, index) => {
//     console.log(`\n--- Chunk ${index + 1} ---`)
//     console.log(`Content length: ${doc.pageContent.length}`)
//     console.log(`Metadata:`, doc.metadata)
//     console.log(`Preview: ${doc.pageContent.substring(0, 50)}...`)
// })

// map 遍历生成 summaries
const mapSummaries = (state) => {
    // state.contents 是分割出来的文档内容数组
    return state.contents.map(
        (content) => new Send('generateSummary', { content }) // 每个文档内容都调用 generateSummary
    )
}

const mapPrompt = ChatPromptTemplate.fromMessages([
    ['user', '根据如下内容写一个简单的总结: \n\n{context}'],
])

// 根据文档，生成总结
const generateSummary = async (state) => {
    // state.content 是分割出来的一段文档内容
    const prompt = await mapPrompt.invoke({ context: state.content })
    const response = await llm.invoke(prompt)
    return { summaries: [String(response.content)] }
}

const collectSummaries = async (state) => {
    return {
        collapsedSummaries: state.summaries.map(
            (summary) => new Document({ pageContent: summary })
        ),
    }
}

let tokenMax = 1500 // 设置最大 token 限制

// 计算文档的 token 数量
async function lengthFunction(documents) {
    const tokenCounts = await Promise.all(
        documents.map(async (doc) => {
            return llm.getNumTokens(doc.pageContent)
        })
    )
    return tokenCounts.reduce((sum, count) => sum + count, 0)
}

// 继续合并，还是生成最终总结？
async function shouldCollapse(state) {
    let numTokens = await lengthFunction(state.collapsedSummaries)
    if (numTokens > tokenMax) {
        return 'collapseSummaries'
    } else {
        return 'generateFinalSummary'
    }
}

const reducePrompt = ChatPromptTemplate.fromMessages([
    [
        'user',
        `下面是一组总结:
      {docs}
      将这些内容提炼成一个最终的、综合性的总结。`,
    ],
])

async function _reduce(input) {
    const prompt = await reducePrompt.invoke({ docs: input })
    const response = await llm.invoke(prompt)
    return String(response.content)
}

// 生成最后的总结
const generateFinalSummary = async (state) => {
    const response = await _reduce(state.collapsedSummaries)
    return { finalSummary: response }
}


const collapseSummaries = async (state) => {
    const docLists = splitListOfDocs(
        state.collapsedSummaries,
        lengthFunction,
        tokenMax
    )
    const results = []
    for (const docList of docLists) {
        results.push(
            await collapseDocs(docList, _reduce) // 把 docList 中的文档合并为一个文档
        )
    }

    return { collapsedSummaries: results }
}


const OverallState = Annotation.Root({
    contents: Annotation,
    // Notice here we pass a reducer function.
    // This is because we want combine all the summaries we generate
    // from individual nodes back into one list. - this is essentially
    // the "reduce" part
    summaries: Annotation({
        reducer: (state, update) => state.concat(update),
    }),
    collapsedSummaries: Annotation,
    finalSummary: Annotation,
})

const graph = new StateGraph(OverallState)
    .addNode('generateSummary', generateSummary)
    .addNode('collectSummaries', collectSummaries)
    .addNode('collapseSummaries', collapseSummaries)
    .addNode('generateFinalSummary', generateFinalSummary)
    .addConditionalEdges('__start__', mapSummaries, ['generateSummary'])
    .addEdge('generateSummary', 'collectSummaries')
    .addConditionalEdges('collectSummaries', shouldCollapse, [
        'collapseSummaries',
        'generateFinalSummary',
    ])
    .addConditionalEdges('collapseSummaries', shouldCollapse, [
        'collapseSummaries',
        'generateFinalSummary',
    ])
    .addEdge('generateFinalSummary', '__end__')

const app = graph.compile()

let finalSummary = null

for await (const step of await app.stream(
    { contents: splitDocs.map((doc) => doc.pageContent) },
    { recursionLimit: 10 }
)) {
    console.log(Object.keys(step))
    if (step.hasOwnProperty('generateFinalSummary')) {
        finalSummary = step.generateFinalSummary
    }
}

console.log('finalSummary... ', finalSummary)




