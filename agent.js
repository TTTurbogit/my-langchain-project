import 'dotenv/config'
import { TavilySearch } from '@langchain/tavily'
import { ChatDeepSeek } from '@langchain/deepseek'
import { MemorySaver } from '@langchain/langgraph'
import { createReactAgent } from '@langchain/langgraph/prebuilt'
import { HumanMessage } from '@langchain/core/messages'
import { ToolNode } from '@langchain/langgraph/prebuilt'
import { StateGraph, MessagesAnnotation } from '@langchain/langgraph'

// 定义 tools
// const agentTools = [
//     new TavilySearch({
//         maxResults: 3 // 最多查询 3 个结果
//     })
// ]

// // 定义 llm
// const agentModel = new ChatDeepSeek({ 
//     model: 'deepseek-chat', 
//     temperature: 0 
// })

// const agentCheckpoint = new MemorySaver()
// const agent = createReactAgent({
//     llm: agentModel, // 使用之前创建的 llm
//     tools: agentTools, // 使用之前创建的 tools
//     checkpointSaver: agentCheckpoint, // 记忆，保存状态数据
// })

// const agentFinalState = await agent.invoke(
//     { messages: [new HumanMessage('what is the current weather in sf')] },
//     { configurable: { thread_id: '1' } }
// )
// console.log(
//     agentFinalState.messages[agentFinalState.messages.length - 1].content
// )

// const agentNextState = await agent.invoke(
//     { messages: [new HumanMessage('what about Beijing')] },
//     { configurable: { thread_id: '1' } }
// )
// console.log(agentNextState.messages[agentNextState.messages.length - 1].content)

// // streaming
// const stream = await agent.stream(
//     { messages: [new HumanMessage('what is the current weather in sf')] },
//     { configurable: { thread_id: '1' }, streamMode: 'updates' }
//   )
//   for await (const step of stream) {
//     console.log(JSON.stringify(step))
//   }


// Define the tools for the agent to use
const tools = [new TavilySearch({ maxResults: 3 })]
const toolNode = new ToolNode(tools)

// Create a model and give it access to the tools
const model = new ChatDeepSeek({
  model: 'deepseek-chat',
  temperature: 0,
}).bindTools(tools)

function shouldContinue({ messages }) {
    const lastMessage = messages[messages.length - 1]
  
    // If the LLM makes a tool call, then we route to the "tools" node
    if (lastMessage.tool_calls?.length) {
      return 'tools'
    }
    // Otherwise, we stop (reply to the user) using the special "__end__" node
    return '__end__'
  }
  

  async function callModel(state) {
    const response = await model.invoke(state.messages)
  
    // We return a list, because this will get added to the existing list
    return { messages: [response] }
  }
  const workflow = new StateGraph(MessagesAnnotation)
  .addNode('agent', callModel) // 添加节点 agent ，对应 callModel 函数
  .addEdge('__start__', 'agent') // 添加“边”，流程开始就指向 agent 节点
  .addNode('tools', toolNode) // 添加节点 tools ，对应 toolNode
  .addEdge('tools', 'agent') // 添加边，tools 节点指向 agent 节点
  .addConditionalEdges('agent', shouldContinue) // 添加条件边，根据 shouldContinue 函数里的逻辑，有 tool_calls 返回 'tools' 即指向 tools 节点，否则返回 '__end__' 即流程结束

// Finally, we compile it into a LangChain Runnable.
const app = workflow.compile()

const finalState = await app.invoke({
    messages: [new HumanMessage('what is the weather in sf')],
  })

  console.log(finalState.messages[finalState.messages.length - 1].content)
  
  const nextState = await app.invoke({
    // Including the messages from the previous run gives the LLM context.
    // This way it knows we're asking about the weather in NY
    messages: [...finalState.messages, new HumanMessage('what about ny')],
  })

  console.log(nextState.messages[nextState.messages.length - 1].content)
  
