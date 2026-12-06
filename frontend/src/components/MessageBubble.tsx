import { Citation } from '@/types'

interface MessageBubbleProps {
  role: 'user' | 'assistant'
  content: string
  citations?: Citation[]
  isUser: boolean
}

export const MessageBubble = ({
  content,
  citations,
  isUser,
}: MessageBubbleProps) => {
  return (
    <div className={`message-row ${isUser ? 'user' : 'assistant'}`}>
      <div className={`message-bubble ${isUser ? 'user' : 'assistant'}`}>
        <div className={`message-avatar ${isUser ? 'user' : 'assistant'}`}>
          {isUser ? 'U' : 'AI'}
        </div>
        <div className="message-body">
          <p className="message-text">{content}</p>
          {citations && citations.length > 0 && (
            <div className="message-citations">
              {citations.map((citation, i) => (
                <div key={i} className="citation-item">
                  <span className="citation-source">
                    {citation.original_filename}
                    {citation.page_number !== null
                      ? ` (p. ${citation.page_number})`
                      : citation.location_label
                        ? ` (${citation.location_label})`
                        : ''}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
