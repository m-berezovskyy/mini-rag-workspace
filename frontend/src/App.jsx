import { useState } from 'react'
import './App.css'

const API_URL = 'http://127.0.0.1:8000'

function App() {
  const [selectedFile, setSelectedFile] = useState(null)
  const [uploadStatus, setUploadStatus] = useState('')
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [isUploading, setIsUploading] = useState(false)
  const [isSending, setIsSending] = useState(false)

  const getErrorMessage = async (response) => {
    try {
      const data = await response.json()
      return data.detail || 'Something went wrong. Please try again.'
    } catch {
      return 'Something went wrong. Please try again.'
    }
  }

  const handleUpload = async () => {
    if (!selectedFile) {
      setUploadStatus('Choose a PDF file first.')
      return
    }

    const formData = new FormData()
    formData.append('file', selectedFile)

    setIsUploading(true)
    setUploadStatus('Uploading and indexing your PDF...')

    try {
      const response = await fetch(`${API_URL}/upload`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        throw new Error(await getErrorMessage(response))
      }

      const data = await response.json()
      setUploadStatus(
        `${data.file || selectedFile.name} is ready · ${data.chunks_added} chunks indexed`,
      )
      setSelectedFile(null)
    } catch (error) {
      setUploadStatus(error.message || 'Unable to upload the PDF.')
    } finally {
      setIsUploading(false)
    }
  }

  const handleSend = async (event) => {
    event.preventDefault()
    const question = input.trim()

    if (!question || isSending) return

    const userMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: question,
    }

    setMessages((current) => [...current, userMessage])
    setInput('')
    setIsSending(true)

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: question }),
      })

      if (!response.ok) {
        throw new Error(await getErrorMessage(response))
      }

      const data = await response.json()
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          content: data.answer,
          sources: data.sources || [],
        },
      ])
    } catch (error) {
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          content: error.message || 'I could not reach the RAG server.',
          isError: true,
        },
      ])
    } finally {
      setIsSending(false)
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">R</div>
          <div>
            <h1>RAG Workspace</h1>
            <p>Ask questions about your documents</p>
          </div>
        </div>

        <div className="connection-status">
          <span className="status-dot" aria-hidden="true" />
          Local API
        </div>
      </header>

      <section className="upload-panel" aria-labelledby="upload-title">
        <div className="upload-copy">
          <span className="document-icon" aria-hidden="true">PDF</span>
          <div>
            <h2 id="upload-title">Add knowledge</h2>
            <p>Upload a text-based PDF to make it searchable.</p>
          </div>
        </div>

        <div className="upload-actions">
          <label className="file-picker">
            <input
              type="file"
              accept="application/pdf,.pdf"
              onChange={(event) => {
                setSelectedFile(event.target.files?.[0] || null)
                setUploadStatus('')
              }}
            />
            <span>{selectedFile ? selectedFile.name : 'Choose a PDF'}</span>
          </label>
          <button
            type="button"
            className="upload-button"
            onClick={handleUpload}
            disabled={!selectedFile || isUploading}
          >
            {isUploading ? 'Uploading...' : 'Upload PDF'}
          </button>
        </div>

        {uploadStatus && (
          <p className="upload-status" role="status" aria-live="polite">
            {uploadStatus}
          </p>
        )}
      </section>

      <main className="chat-area">
        {messages.length === 0 ? (
          <div className="empty-state">
            <div className="empty-mark" aria-hidden="true">R</div>
            <h2>Start a conversation</h2>
            <p>
              Upload a PDF, then ask a question. Answers will be grounded in
              your document.
            </p>
          </div>
        ) : (
          <div className="message-list" aria-live="polite">
            {messages.map((message) => (
              <article className={`message-row ${message.role}`} key={message.id}>
                <div className="avatar" aria-hidden="true">
                  {message.role === 'user' ? 'You' : 'AI'}
                </div>
                <div className={`message-content ${message.isError ? 'error' : ''}`}>
                  <span className="message-author">
                    {message.role === 'user' ? 'You' : 'RAG Assistant'}
                  </span>
                  <p>{message.content}</p>

                  {message.sources?.length > 0 && (
                    <div className="sources" aria-label="Answer sources">
                      {message.sources.map((source, index) => (
                        <span
                          className="source-chip"
                          key={`${source.file}-${source.page}-${index}`}
                        >
                          {source.file} · p. {source.page}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </article>
            ))}

            {isSending && (
              <div className="message-row assistant" aria-label="AI is thinking">
                <div className="avatar" aria-hidden="true">AI</div>
                <div className="thinking-dots" aria-hidden="true">
                  <span />
                  <span />
                  <span />
                </div>
              </div>
            )}
          </div>
        )}
      </main>

      <footer className="composer-wrap">
        <form className="composer" onSubmit={handleSend}>
          <input
            type="text"
            value={input}
            onChange={(event) => setInput(event.target.value)}
            placeholder="Ask a question about your PDF..."
            aria-label="Chat message"
            autoComplete="off"
            disabled={isSending}
          />
          <button type="submit" disabled={!input.trim() || isSending}>
            <span>{isSending ? 'Thinking' : 'Send'}</span>
            <span className="send-arrow" aria-hidden="true">↑</span>
          </button>
        </form>
        <p>Answers are generated from your uploaded documents.</p>
      </footer>
    </div>
  )
}

export default App
