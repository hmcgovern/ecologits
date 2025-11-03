#!/usr/bin/env python3
"""
Corrected example of using Ecologits with OpenAI agents SDK.

This example shows the proper way to use the instrumented methods
without running into event loop conflicts.
"""

import asyncio
from ecologits import EcoLogits
from agents import Agent, Runner

# Initialize Ecologits with agents support
EcoLogits.init(providers=["openai_agents"])

async def main():
    """Main async function demonstrating proper usage."""
    try:
        # Create an agent
        agent = Agent(
            name="helpful_assistant",
            model="gpt-4",
            instructions="You are a helpful assistant. Respond briefly."
        )
        
        print("🧪 Testing Ecologits with OpenAI agents SDK")
        print("=" * 50)
        
        # 1. Test async run (RECOMMENDED)
        print("\n1. Testing Runner.run (async - RECOMMENDED):")
        result1 = await Runner.run(agent, "Hello, how are you?")
        print(f"   Result type: {type(result1)}")
        
        if hasattr(result1, 'impacts') and result1.impacts:
            print(f"   Energy consumption: {result1.impacts.energy.value} kWh")
            print(f"   GHG emissions: {result1.impacts.gwp.value} kgCO2eq")
            
            if result1.impacts.has_warnings:
                print("   Warnings:")
                for warning in result1.impacts.warnings:
                    print(f"     - {warning}")
        
        # 2. Test streaming
        print("\n2. Testing Runner.run_streamed (streaming):")
        async for result2 in Runner.run_streamed(agent, "Tell me a short joke"):
            print(f"   Stream result type: {type(result2)}")
            if hasattr(result2, 'impacts') and result2.impacts:
                print(f"   Stream energy: {result2.impacts.energy.value} kWh")
            break  # Just test first result
        
        print("\n✅ All tests completed successfully!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

def sync_wrapper():
    """Wrapper function for sync usage - avoids run_sync event loop issues."""
    try:
        # Create an agent
        agent = Agent(
            name="helpful_assistant",
            model="gpt-4",
            instructions="You are a helpful assistant. Respond briefly."
        )
        
        print("🔄 Testing in sync context (using asyncio.run):")
        
        # Use asyncio.run to create a new event loop
        result = asyncio.run(Runner.run(agent, "Hello from sync context!"))
        
        print(f"   Result type: {type(result)}")
        if hasattr(result, 'impacts') and result.impacts:
            print(f"   Energy consumption: {result.impacts.energy.value} kWh")
            print(f"   GHG emissions: {result.impacts.gwp.value} kgCO2eq")
        
        print("✅ Sync wrapper test completed!")
        
    except Exception as e:
        print(f"❌ Sync wrapper error: {e}")

if __name__ == "__main__":
    # Test async usage (recommended)
    asyncio.run(main())
    
    print("\n" + "=" * 50)
    
    # Test sync wrapper (alternative approach)
    sync_wrapper()
