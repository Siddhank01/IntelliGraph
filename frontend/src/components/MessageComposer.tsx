import { useRef } from 'react'

interface MessageComposerProps {
  value: string
  onChange: (value: string) => void
  onSend: () => void
  onKeyDown: (e: React.KeyboardEvent<HTMLTextAreaElement>) => void
  disabled: boolean
  placeholder: string
}

export const MessageComposer = ({
  value,
  onChange,
  onSend,
  onKeyDown,
  disabled,
  placeholder,
}: MessageComposerProps) => {
  const inputRef = useRef<HTMLTextAreaElement>(null)

  return (
    <div className="composer-wrapper">
      <div className="composer-box">
        <textarea
          ref={inputRef}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder={placeholder}
          rows={1}
          className="composer-input"
          disabled={disabled}
          aria-label="Message composer"
          autoComplete="off"
        />
        <button
          type="button"
          onClick={onSend}
          className="composer-send-btn"
          aria-label="Send message"
          disabled={disabled || !value.trim()}
        >
          Send
        </button>
      </div>
    </div>
  )
}
