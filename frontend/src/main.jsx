import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './style.css'

const examples = [
  ['Payments & UPI', 'When will a failed UPI payment be refunded?'],
  ['Personal loans', 'What happens if I close my personal loan at 18 months?'],
  ['KYC & security', 'What do I need for Video KYC?'],
]

function Sources({ sources }) {
  if (!sources.length) return null
  return (
    <div className="sources">
      <h3>Policy sources</h3>
      {sources.map(({ source, page, section, policy_clause, quote }, index) => (
        <details key={index}>
          <summary>{[source, `Page ${page}`, section, policy_clause].filter(Boolean).join(' · ')}</summary>
          <blockquote>{quote}</blockquote>
        </details>
      ))}
    </div>
  )
}

function App() {
  const [turns, setTurns] = useState([])
  const [question, setQuestion] = useState('')
  const [followUp, setFollowUp] = useState(false)
  const [pending, setPending] = useState('')
  const [error, setError] = useState('')
  const end = useRef(null)
  const input = useRef(null)
  const previousTopic = turns.findLast(({ result }) => result.status === 'answered')?.topic

  useEffect(() => {
    if (turns.length || pending) end.current?.scrollIntoView({ block: 'nearest' })
  }, [turns, pending])

  async function submit(event) {
    event.preventDefault()
    const text = question.trim()
    if (!text || pending) return

    const parent = followUp ? previousTopic : undefined
    setError('')
    setPending(text)
    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: text, previous_question: parent }),
      })
      if (!response.ok) throw new Error('Request failed')
      const result = await response.json()
      setTurns((history) => [...history, { text, topic: parent ?? text, result }])
      setQuestion('')
      setFollowUp(false)
    } catch {
      setError('The assistant is temporarily unavailable. Please try again.')
    } finally {
      setPending('')
    }
  }

  return (
    <main>
      <header>
        <div className="brand"><span aria-hidden="true" className="mark">F</span> FinBase</div>
        <button className="reset" type="button" disabled={Boolean(pending) || (!turns.length && !question)}
          onClick={() => {
            setTurns([])
            setQuestion('')
            setFollowUp(false)
            setError('')
            input.current?.focus()
          }}>New chat</button>
      </header>
      <div className="workspace">
        <aside>
          <h1>Customer support</h1>
          <p>Ask about FinBase products and see the policies behind each answer.</p>
          <nav aria-label="Suggested questions" className="examples">
            {examples.map(([label, example]) => (
              <button key={label} type="button" disabled={Boolean(pending)} onClick={() => {
                setFollowUp(false)
                setQuestion(example)
                input.current?.focus()
              }}><span>{label}</span><span aria-hidden="true">↗</span></button>
            ))}
          </nav>
        </aside>
        <div className="chat">
      <section className="conversation" aria-label="Conversation">
        <div role="log" aria-label="Messages">
          {!turns.length && !pending && (
            <div className="answer welcome">
              <h2>Welcome to FinBase</h2>
              <p>How can I help? Start with a suggested topic or ask your own question.</p>
            </div>
          )}
          {turns.map(({ text, result }, index) => (
            <article key={index}>
              <p className="question"><span className="sr-only">You asked. </span>{text}</p>
              <div className="answer">
                <h2>FinBase assistant</h2>
                <p>{result.answer}</p>
                <Sources sources={result.sources} />
              </div>
            </article>
          ))}
          {pending && <p className="question">{pending}</p>}
        </div>
        {pending && <p role="status" className="status">Searching FinBase policies…</p>}
        <div ref={end} />
      </section>

      <form onSubmit={submit}>
        <label htmlFor="question">Your question</label>
        <div className="composer">
          <textarea id="question" ref={input} rows={2} maxLength={1000} value={question}
            onChange={(event) => setQuestion(event.target.value)} disabled={Boolean(pending)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault()
                event.currentTarget.form.requestSubmit()
              }
            }}
            placeholder="Ask about a product or policy" />
          <button className="send" disabled={Boolean(pending) || !question.trim()}>Send</button>
        </div>
        {previousTopic && (
          <label className="follow-up">
            <input type="checkbox" checked={followUp} disabled={Boolean(pending)}
              onChange={(event) => setFollowUp(event.target.checked)} />
            Use the previous topic for this follow-up
          </label>
        )}
        {error && <p role="alert" className="error">{error}</p>}
      </form>
      </div>
      </div>
    </main>
  )
}

createRoot(document.getElementById('root')).render(<App />)
