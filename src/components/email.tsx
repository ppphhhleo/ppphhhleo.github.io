'use client';
import { useState } from "react";

export default function Email() {
  const [copied, setCopied] = useState(false);
  const email = "pan00342@umn.edu";

  const handleCopy = () => {
    navigator.clipboard.writeText(email).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  };

  return (
    <span
      className="group font-semibold cursor-pointer select-none"
      onClick={handleCopy}
    >
      {copied ? (
        <>
          {email}
          <span className="hidden group-hover:inline text-sm font-normal text-[--muted]">
            {" Copied!"}
          </span>
        </>
      ) : (
        <>
          {email}
          <span className="hidden group-hover:inline text-sm font-normal text-[--muted]">
            {" (Click to copy)"}
          </span>
        </>
      )}
    </span>
  );
}
