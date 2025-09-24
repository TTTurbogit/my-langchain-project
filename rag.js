import path from 'path'
import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf'
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters'
import { AlibabaTongyiEmbeddings } from '@langchain/community/embeddings/alibaba_tongyi'
import { MemoryVectorStore } from 'langchain/vectorstores/memory'
import 'dotenv/config'

const pdfPath = path.resolve('data/notice.pdf')
const loader = new PDFLoader(pdfPath)

const docs = await loader.load()


const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  })
const allSplits = await textSplitter.splitDocuments(docs)
console.log('allSplits.length:', allSplits.length)
  
const embeddings = new AlibabaTongyiEmbeddings({})
const vectorStore = new MemoryVectorStore(embeddings)
await vectorStore.addDocuments(allSplits)

const results1 = await vectorStore.similaritySearch(
    '善后处置有哪些?'
)
console.log('results1:', results1.length, results1[0])
  
